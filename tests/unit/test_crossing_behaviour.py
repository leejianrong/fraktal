"""Cars give way to people on a zebra and people wait for a gap (FRK-185)."""

import dataclasses

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from fraktal import agents, markings, sim, walknet

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(  # one straight arterial with a zebra across it at x = 300
    {"road_class": ["arterial"], "width_m": [12.0], "bridge": [0.0]},
    geometry=[LineString([(0, 250), (600, 250)])],
)
ZEBRA = markings.Zebra(300.0, 250.0, 1.0, 0.0, 12.0, "arterial")
GRAPH = agents.build_graph(STREET, BOUNDS)
LINE_X = 300.0 - 1.5 - 0.5 - 2.25  # where a stopped car's centre can be at most (before its gap)


def _world(cars: float = 2.0) -> sim.World:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=cars), people_per_km=2.0, stops_per_min=0.0
    )
    return sim.World(GRAPH, 5, config, [ZEBRA])


def _heading_east(world: sim.World) -> np.ndarray:
    _, _, head = world.car_positions()
    return np.cos(head) > 0.5


def _place_car(world: sim.World, east: bool, x: float, v: float) -> None:
    i = int(np.flatnonzero(_heading_east(world) == east)[0])
    world.s[i] = x if east else 600.0 - x
    world.v[i] = v


def _cross_arc(world: sim.World) -> int:
    assert world.net is not None
    return int(np.flatnonzero(world.net.arc_kind == walknet.CROSS)[0])


def _kerb_before(world: sim.World, cross: int) -> int:
    """The footpath arc that ends where crossing arc ``cross`` starts."""
    assert world.net is not None
    node = world.net.arc_to[world.net.arc_rev[cross]]
    walk = (world.net.arc_to == node) & (world.net.arc_kind == walknet.WALK)
    return int(np.flatnonzero(walk)[0])


def _stand_on_crossing(world: sim.World) -> None:
    world.p_arc[0], world.p_pos[0], world.p_stop[0] = _cross_arc(world), 3.0, 600.0


def _east_car_x(world: sim.World) -> tuple[float, float]:
    east = np.flatnonzero(_heading_east(world))[0]
    x, _, _ = world.car_positions()
    return float(x[east]), float(world.v[east])


def _a_world_with_an_eastbound_car() -> sim.World:
    for cars in (2.0, 3.0, 4.0, 5.0):
        w = _world(cars=cars)
        if _heading_east(w).any():
            return w
    raise AssertionError("no eastbound car in any of the seeds")


def test_a_car_stops_for_a_person_on_the_crossing_and_goes_on_when_they_leave() -> None:
    free = _a_world_with_an_eastbound_car()
    _place_car(free, True, 150.0, 10.0)
    free.p_stop[0] = 0.0
    walker = _a_world_with_an_eastbound_car()
    _place_car(walker, True, 150.0, 10.0)
    _stand_on_crossing(walker)
    free.p_arc[0] = walker.p_arc[0]  # same place, but free to move off at once...
    free.p_pos[0] = walker.p_pos[0]
    free.p_pace[0] = 20.0  # ...and gone in a moment
    free.step(300)
    walker.step(300)
    x, v = _east_car_x(walker)
    assert x < LINE_X + 0.2 and v < 0.2  # stopped at the line, not on the stripes
    assert _east_car_x(free)[0] > 320  # the same car drove straight over when nobody stood there
    walker.p_stop[0] = 0.0
    walker.p_pace[0] = 20.0
    walker.step(300)  # the person walks off the road: the car goes on
    assert _east_car_x(walker)[0] > 320


def test_cars_queue_behind_the_one_that_stopped() -> None:
    w = _world(cars=10.0)
    for i, at in enumerate((100.0, 130.0, 160.0)):
        east = np.flatnonzero(_heading_east(w))
        if i < len(east):
            w.s[east[i]], w.v[east[i]] = at, 10.0
    _stand_on_crossing(w)
    w.step(500)
    x, _, _ = w.car_positions()
    heading_east = _heading_east(w)
    queue = np.sort(x[heading_east])
    assert len(queue) >= 2 and (w.v[heading_east] < 0.3).all()
    assert queue[-1] < LINE_X + 0.2
    assert np.diff(queue).min() > 4.5  # nobody drove into the car in front


def test_a_person_waits_at_the_kerb_until_the_car_has_passed() -> None:
    w = _a_world_with_an_eastbound_car()
    _place_car(w, True, 265.0, 11.0)  # 35 m short: close enough to matter
    assert w.net is not None
    cross = _cross_arc(w)
    kerb = _kerb_before(w, cross)
    assert w.net.arc_kind[kerb] == walknet.WALK
    w.p_arc[0], w.p_pos[0], w.p_next[0] = kerb, w.net.arc_len[kerb], cross
    entered_with_car_at = None
    for _ in range(400):
        w.step()
        if entered_with_car_at is None and w.p_arc[0] == cross:
            entered_with_car_at = _east_car_x(w)[0]
    assert entered_with_car_at is not None, "the person never crossed"
    assert (
        entered_with_car_at > 300.0 + 1.5 + 4.5 - 0.5
    )  # only once the car was clear of the stripes


def test_after_waiting_long_enough_a_person_steps_out_into_a_gap_the_car_can_stop_in() -> None:
    def run(assertive_s: float) -> tuple[int, float]:
        w = _a_world_with_an_eastbound_car()
        w.config = dataclasses.replace(w.config, assertive_s=assertive_s)
        _place_car(w, True, 270.0, 10.0)  # 30 m short: too close to be polite, far enough to stop
        assert w.net is not None
        cross = _cross_arc(w)
        kerb = _kerb_before(w, cross)
        w.p_arc[0], w.p_pos[0], w.p_next[0] = kerb, w.net.arc_len[kerb], cross
        stepped_out_at, furthest = -1, 0.0
        for tick in range(200):
            w.step()
            if w.p_arc[0] == cross:
                stepped_out_at = tick if stepped_out_at < 0 else stepped_out_at
                furthest = max(furthest, _east_car_x(w)[0])  # how far the car got meanwhile
        return stepped_out_at, furthest

    patient_at, _ = run(assertive_s=60.0)
    assertive_at, furthest = run(assertive_s=0.0)
    assert assertive_at == 0  # stepped out at once, into a gap the car can still stop in
    assert patient_at > 20  # the patient one let the car go by first (it needs ~3 s)
    assert furthest < LINE_X + 0.2  # the car stopped at the line the whole time they were on it


def test_a_busy_mixed_junction_has_no_car_person_overlap_and_cars_do_stop() -> None:
    lines = [
        markings.RoadLine([(0, 250), (500, 250)], 12.0, "arterial"),
        markings.RoadLine([(250, 0), (250, 250)], 6.0, "local"),
        markings.RoadLine([(250, 250), (250, 500)], 6.0, "local"),
    ]
    roads = gpd.GeoDataFrame(
        {"road_class": [r.road_class for r in lines], "width_m": [r.width_m for r in lines],
         "bridge": [0.0] * 3},
        geometry=[LineString(r.xy) for r in lines],
    )  # fmt: skip
    zebras = markings.zebra_crossings(lines, "manila_quezon")
    graph = agents.build_graph(roads, (0.0, 0.0, 500.0, 500.0))
    w = sim.World(
        graph, 11,
        sim.SimConfig(traffic=agents.TrafficConfig(cars_per_km=40.0), people_per_km=120.0,
                      duration_s=330.0),
        zebras,
    )  # fmt: skip
    assert w.net is not None
    worst, stopped_for_people, crossings = 9.0, 0, 0
    for _ in range(600):  # five minutes, a look every half second
        w.step(5)
        cx, cy, ch = w.car_positions()
        p = w.people_snapshot()
        on = w.net.arc_kind[w.p_arc] == walknet.CROSS
        crossings += int(on.sum())
        for px, py in zip(p["x"][on], p["y"][on], strict=True):
            dx, dy = px - cx, py - cy
            along = dx * np.cos(ch) + dy * np.sin(ch)
            lateral = np.abs(-dx * np.sin(ch) + dy * np.cos(ch))
            near = (np.abs(along) < 2.25 + 0.3) & (lateral < 1.0 + 0.3)
            if near.any():
                worst = min(worst, 0.0)
            elif len(cx):
                worst = min(worst, float(np.hypot(dx, dy).min()))
        if on.any():
            busy = w._busy_crossings()
            assert busy is not None
            stopped_for_people += int(
                (
                    (w.v < 0.3)
                    & (
                        np.hypot(cx[:, None] - busy[0][None], cy[:, None] - busy[1][None]).min(
                            axis=1
                        )
                        < 15.0
                    )
                ).sum()
            )
    assert crossings > 20  # people really crossed
    assert worst > 0.0, "a car and a person overlapped"
    assert stopped_for_people > 0  # and cars stopped for them
