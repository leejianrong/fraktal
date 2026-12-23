import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString

from fraktal import agents, markings, sim, walknet

BOUNDS = (0.0, 0.0, 500.0, 500.0)
LINES = [
    markings.RoadLine([(0, 250), (500, 250)], 12.0, "arterial"),
    markings.RoadLine([(250, 0), (250, 250)], 6.0, "local"),
    markings.RoadLine([(250, 250), (250, 500)], 6.0, "local"),
]
ROADS = gpd.GeoDataFrame(
    {
        "road_class": [r.road_class for r in LINES],
        "width_m": [r.width_m for r in LINES],
        "bridge": [0.0] * 3,
    },
    geometry=[LineString(r.xy) for r in LINES],
)
GRAPH = agents.build_graph(ROADS, BOUNDS)
ZEBRAS = markings.zebra_crossings(LINES, "manila_quezon")


def _reach(net: walknet.WalkNet, start: int) -> set[int]:
    seen, todo = {start}, [start]
    while todo:
        n = todo.pop()
        for a in net.out_arc[net.out_off[n] : net.out_off[n + 1]]:
            m = int(net.arc_to[a])
            if m not in seen:
                seen.add(m)
                todo.append(m)
    return seen


def test_zebras_are_the_painted_ones_once_each() -> None:
    assert (
        len(ZEBRAS) == 4
    )  # one on each approach of the arterial to the junction, two on the side roads
    assert markings.zebra_crossings(LINES, "river_plain") == []  # a style with no crossings
    assert markings.zebra_crossings(LINES, "no-such-biome") == []


def test_the_network_is_complete_and_connected() -> None:
    net = walknet.build(GRAPH, ZEBRAS)
    assert (net.arc_rev >= 0).all()
    assert (net.arc_rev[net.arc_rev] == np.arange(net.n_arcs)).all()  # every arc has its way back
    assert (net.arc_kind == walknet.CROSS).sum() == 2 * len(ZEBRAS)
    assert len(_reach(net, 0)) == len(net.node_xy)


def test_without_crossings_the_two_sides_of_a_road_are_cut_apart() -> None:
    net = walknet.build(GRAPH, [])
    assert (net.arc_kind == walknet.CROSS).sum() == 0
    assert len(_reach(net, 0)) < len(net.node_xy)  # no way over the road at all
    with_zebras = walknet.build(GRAPH, ZEBRAS)
    assert len(_reach(with_zebras, 0)) > len(_reach(net, 0))


def test_a_cross_arc_spans_the_road_at_its_zebra() -> None:
    net = walknet.build(GRAPH, ZEBRAS)
    for a in np.flatnonzero(net.arc_kind == walknet.CROSS):
        z = ZEBRAS[int(net.arc_cross[a])]
        p = net.arc_points(int(a))
        start, end = p[0], p[-1]
        t = np.array([z.tx, z.ty])
        for point in (start, end):  # both ends are level with the zebra, on opposite kerbs
            assert abs((point - [z.x, z.y]) @ t) < 0.5
        across = np.array([-z.ty, z.tx])
        assert (start - end) @ across == pytest.approx(
            np.sign((start - end) @ across) * (z.road_width_m + 2 * 1.2), abs=0.5
        )


def test_people_are_on_footpaths_and_cross_roads_only_on_zebras() -> None:
    config = sim.SimConfig(people_per_km=80.0, duration_s=60.0)
    world = sim.World(GRAPH, 7, config, ZEBRAS)
    assert len(world.people_ids) > 60
    road = shapely.union_all(
        [
            shapely.LineString(e.coords).buffer(e.width_m / 2.0 - 0.1, cap_style="flat")
            for e in GRAPH.edges
        ]
    )
    crossed = 0
    for _ in range(600):  # five simulated minutes, a look every half second
        world.step(5)
        p = world.people_snapshot()
        inside = shapely.contains_xy(road, p["x"], p["y"])
        for x, y in zip(p["x"][inside], p["y"][inside], strict=True):
            crossed += 1
            on_stripes = any(
                abs((x - z.x) * z.tx + (y - z.y) * z.ty) < 1.0
                and np.hypot(x - z.x, y - z.y) < z.road_width_m / 2 + 0.5
                for z in ZEBRAS
            )
            assert on_stripes, (
                f"a person is in the road at ({x:.1f}, {y:.1f}), away from every zebra"
            )
    assert crossed > 0  # people did cross, so the check above had something to check


def test_people_walk_and_sometimes_stand() -> None:
    world = sim.World(GRAPH, 7, sim.SimConfig(people_per_km=80.0), ZEBRAS)
    start = world.people_snapshot()
    still = 0
    for _ in range(100):
        world.step(5)
        still += int((world.people_snapshot()["speed"] == 0).sum())
    end = world.people_snapshot()
    assert np.hypot(end["x"] - start["x"], end["y"] - start["y"]).mean() > 10.0
    assert still > 0
    assert (np.abs(end["heading"]) <= np.pi).all()


def test_a_run_with_people_is_deterministic_and_resumes() -> None:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=20.0), people_per_km=60.0, duration_s=60.0
    )

    def make() -> sim.World:
        return sim.World(GRAPH, 3, config, ZEBRAS)

    a, b, c = make(), make(), sim.World(GRAPH, 4, config, ZEBRAS)
    for w in (a, b, c):
        w.step(400)
    assert a.sim_sha256 == b.sim_sha256 != c.sim_sha256
    first = make()
    first.step(150)
    resumed = make()
    resumed.restore(first.checkpoint())
    resumed.step(250)
    assert resumed.sim_sha256 == a.sim_sha256
    assert np.array_equal(resumed.p_pos, a.p_pos)


def test_no_people_without_a_density_and_dead_ends_turn_them_round() -> None:
    assert sim.World(GRAPH, 1, sim.SimConfig(), ZEBRAS).people_ids == []
    world = sim.World(GRAPH, 2, sim.SimConfig(people_per_km=200.0, stops_per_min=0.0), ZEBRAS)
    world.step(3000)  # five minutes of walking at 1.4 m/s reaches every end of a 1 km network
    p = world.people_snapshot()
    assert (p["x"] > -5).all() and (p["x"] < 505).all()  # nobody walked off the tile
