"""Groups of people who walk in formation behind a leader and go where it goes (FRK-199)."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, sim, simrun
from fraktal.agents import AgentError

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {
        "road_class": ["arterial", "local", "local"],
        "width_m": [12.0, 6.0, 6.0],
        "bridge": [0.0] * 3,
    },
    geometry=[
        LineString([(0, 250), (600, 250)]),
        LineString([(300, 0), (300, 250)]),
        LineString([(300, 250), (300, 500)]),
    ],
)
GRAPH = agents.build_graph(STREET, BOUNDS)
ZEBRA = markings.Zebra(200.0, 250.0, 1.0, 0.0, 12.0, "arterial")  # mid-block, west of the junction
CONFIG = sim.SimConfig(
    traffic=agents.TrafficConfig(cars_per_km=8.0),
    people_per_km=70.0,
    group_share=0.5,
    group_size=(3, 5),
    stops_per_min=1.0,
    duration_s=200.0,
)


def _world(config: sim.SimConfig = CONFIG, seed: int = 9) -> sim.World:
    return sim.World(GRAPH, seed, config, [ZEBRA])


def _members(w: sim.World, g: int) -> np.ndarray:
    return np.flatnonzero(w.p_group == g)


def _spread(w: sim.World, g: int) -> float:
    """The most any member is from their leader, metres."""
    p = w.people_snapshot()
    members = _members(w, g)
    lead = w.group_leader[g]
    return float(np.hypot(p["x"][members] - p["x"][lead], p["y"][members] - p["y"][lead]).max())


def test_groups_form_by_seed_with_a_leader_who_goes_at_the_slowest_pace() -> None:
    w = _world()
    assert len(w.group_ids) >= 3 and w.group_ids[0] == "group-0000"
    again = _world()
    assert (w.p_lead == again.p_lead).all() and (w.p_gap == again.p_gap).all()
    assert not (_world(seed=10).p_lead == w.p_lead).all()
    for g, lead in enumerate(w.group_leader):
        members = _members(w, g)
        assert 3 <= len(members) <= 5 and members[0] == lead and w.p_lead[lead] == lead
        assert (w.p_pace[members] == w.p_pace[members].min()).all()
        assert w.p_gap[lead] == 0.0 and (w.p_gap[members[1:]] > 0.0).all()
        assert set(np.sign(w.p_lat[members[1:]])) <= {-1.0, 1.0}
    assert (w.p_lead[w.p_group < 0] == -1).all()
    alone = _world(sim.SimConfig(traffic=CONFIG.traffic, people_per_km=70.0))
    assert alone.group_ids == [] and (alone.p_lead == -1).all()
    attrs = w.people_attributes()
    assert attrs["group"][w.group_leader[0]] == "group-0000"
    assert attrs["role"][w.group_leader[0]] == "leader" and "member" in attrs["role"]
    assert attrs["role"][int(np.flatnonzero(w.p_group < 0)[0])] == "walker"


def test_a_group_keeps_its_formation_while_it_walks_round_corners() -> None:
    w = _world()
    gap = {g: float(w.p_gap[_members(w, g)].max()) for g in range(len(w.group_ids))}
    worst, moved = 0.0, set()
    start = w.people_snapshot()
    for tick in range(1500):
        w.step()
        if tick % 5 == 0:
            for g in range(len(w.group_ids)):
                worst = max(worst, _spread(w, g) - gap[g])
    end = w.people_snapshot()
    for g in range(len(w.group_ids)):
        lead = w.group_leader[g]
        if np.hypot(end["x"][lead] - start["x"][lead], end["y"][lead] - start["y"][lead]) > 5.0:
            moved.add(g)
    assert len(moved) >= 2  # they went somewhere
    assert worst < 1.0  # the Euclid spread never beats the path gap by more than a metre
    for g in range(len(w.group_ids)):  # nobody was stacked on the leader: pairs stay abreast
        members = _members(w, g)[1:]
        p = w.people_snapshot()
        assert np.hypot(p["x"][members] - p["x"][w.group_leader[g]],
                        p["y"][members] - p["y"][w.group_leader[g]]).min() > 0.4  # fmt: skip


def test_a_group_of_five_reaches_its_goal_within_a_formation_tolerance() -> None:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=8.0), people_per_km=40.0, group_share=1.0,
        group_size=(5, 5), stops_per_min=0.0, duration_s=400.0,
    )  # fmt: skip
    w = _world(config)
    assert w.net is not None
    start = w.people_snapshot()
    # a group on the arterial west of the junction: the zebra is its only way to the other side
    g = next(k for k, lead in enumerate(w.group_leader) if 20.0 < start["x"][lead] < 280.0
             and abs(start["y"][lead] - 250.0) < 30.0)  # fmt: skip
    assert len(_members(w, g)) == 5
    lead = w.group_leader[g]
    side = start["y"][lead] < 250.0
    goal_x, goal_y = 293.0, 258.0 if side else 242.0  # at the junction, the other side
    node, away = w.net.nearest_node(goal_x, goal_y)
    assert away < 6.0 and np.isfinite(w.net.distances_to(node)[w.net.arc_to[w.p_arc[lead]]])
    w.group_goal(w.group_ids[g], goal_x, goal_y)
    crossing: set[int] = set()
    for _ in range(9000):
        w.step()
        on = w.net.arc_kind[w.p_arc] == 2
        crossing |= {int(m) for m in np.flatnonzero(on & (w.p_group == g))}
        if w.p_goal[lead] == -2:
            break
    assert w.p_goal[lead] == -2, "the leader never arrived"
    assert len(crossing) == 5, "the whole group should have crossed the arterial on the zebra"
    assert w.p_goal[lead] == -2, "the leader never arrived"
    w.step(200)  # the rest catch up
    p = w.people_snapshot()
    members = _members(w, g)
    near = np.hypot(
        p["x"][members] - w.net.node_xy[node][0], p["y"][members] - w.net.node_xy[node][1]
    )
    span = float(w.p_gap[members].max())
    assert near.max() < span + 1.5  # all within the formation's own length of the goal
    assert (
        np.hypot(p["x"][members] - p["x"][lead], p["y"][members] - p["y"][lead]).max() < span + 0.5
    )
    assert (p["speed"][members] == 0.0).all()  # they stand there
    before = w.sim_sha256
    w.step(50)
    assert w.p_goal[lead] == -2 and w.sim_sha256 != before  # still there; the chain moves on


def test_group_state_replays_and_resumes_from_a_checkpoint(tmp_path: Path) -> None:
    probe = _world()  # goals each group can walk to: the corner nearest a far point
    first = probe.corner_near("group-0000", 590.0, 262.0)
    second = probe.corner_near("group-0001", 10.0, 238.0)
    commands = [
        simrun.Command(10, "group_goal", "group-0000", pose=(*first, 0.0, 0.0)),
        simrun.Command(400, "group_goal", "group-0001", pose=(*second, 0.0, 0.0)),
    ]
    record = simrun.run(
        GRAPH, 9, CONFIG, 900, tmp_path / "r", commands=commands, crossings=[ZEBRA],
        checkpoint_every=300,
    )  # fmt: skip
    lines = [json.loads(x) for x in (tmp_path / "r" / "commands.jsonl").read_text().splitlines()]
    assert lines[0] == {"tick": 10, "kind": "group_goal", "group": "group-0000",
                        "x": first[0], "y": first[1]}  # fmt: skip
    assert (
        simrun.replay(GRAPH, tmp_path / "r", crossings=[ZEBRA])["sim_sha256"]
        == record["sim_sha256"]
    )
    resumed = simrun.replay(GRAPH, tmp_path / "r", from_tick=600, crossings=[ZEBRA])
    assert resumed["sim_sha256"] == record["sim_sha256"]
    plain = simrun.run(GRAPH, 9, CONFIG, 900, tmp_path / "p", crossings=[ZEBRA])
    assert plain["sim_sha256"] != record["sim_sha256"]


def test_bad_group_commands_are_named(tmp_path: Path) -> None:
    ids, groups = ["car-0000"], ["group-0000"]
    ok = {"tick": 1, "kind": "group_goal", "group": "group-0000", "x": 5.0, "y": 6.0}
    for bad, message in (
        ({**ok, "group": "group-0099"}, "no such group"),
        ({**ok, "x": float("inf")}, "finite"),
        ({k: v for k, v in ok.items() if k != "y"}, "not a command"),
    ):
        with pytest.raises(simrun.RunError, match=message):
            simrun.parse_commands(json.dumps(bad), ids, 10, groups=groups)
    assert simrun.parse_commands(json.dumps(ok), ids, 10, groups=groups)[0].car == "group-0000"
    w = _world()
    with pytest.raises(AgentError, match="no such group"):
        w.group_goal("group-0099", 0.0, 0.0)
    with pytest.raises(AgentError, match="within"):
        w.group_goal("group-0000", 3000.0, 3000.0)
    now = w.people_snapshot()  # east of the junction no zebra joins the two sides of the arterial
    east = [k for k, lead in enumerate(w.group_leader)
            if now["x"][lead] > 320.0 and abs(now["y"][lead] - 250.0) < 10.0]  # fmt: skip
    assert east, "this seed should put a group on the east footpaths"
    lead = w.group_leader[east[0]]
    across = 242.0 if now["y"][lead] > 250.0 else 258.0
    with pytest.raises(AgentError, match="cannot walk"):
        w.group_goal(w.group_ids[east[0]], 590.0, across)
    with pytest.raises(AgentError, match="group_share"):
        _world(sim.SimConfig(people_per_km=10.0, group_share=1.5))


def test_baked_tracks_carry_group_and_role_and_they_reach_tracks_json(tmp_path: Path) -> None:
    simrun.run(GRAPH, 9, CONFIG, 100, tmp_path / "r", crossings=[ZEBRA])
    cars, people = simrun.bake(GRAPH, tmp_path / "r", 5.0, [ZEBRA])
    assert cars.attrs is None and people.attrs is not None
    w = _world()
    assert people.attrs == w.people_attributes()
    d = people.as_dict()
    assert d["attrs"]["group"][w.group_leader[0]] == "group-0000"
    back = agents.tracks_from_dict(json.loads(json.dumps(d)))
    assert back.attrs == people.attrs
    import rasterio

    from fraktal import tracks as tracks_mod

    frames = people.x.shape[1]
    blank = np.zeros((3, 8, 8), dtype="uint8")  # no detections: the labels still land on tracks
    files = []
    for k in range(frames):
        files.append(tmp_path / f"frame_{k:04d}.png")
        with rasterio.open(files[-1], "w", driver="PNG", count=3, dtype="uint8",
                           height=8, width=8) as d:  # fmt: skip
            d.write(blank)
    entries = tracks_mod.from_labels(files, people, 0, "person")["tracks"]
    lead = w.group_leader[0]
    assert entries[lead]["group"] == "group-0000" and entries[lead]["role"] == "leader"
    assert entries[int(np.flatnonzero(w.p_group < 0)[0])]["role"] == "walker"


def test_a_scripted_avatar_is_the_same_commands_a_human_sends() -> None:
    path = [(50.0, 247.0), (250.0, 247.0), (250.0, 200.0)]
    cmds = simrun.avatar_path(path, 10.0, 20, 400)
    assert cmds[0].tick == 20 and cmds[0].kind == "avatar" and cmds[0].pose is not None
    assert cmds[0].pose[:2] == (50.0, 247.0) and cmds[0].pose[3] == 10.0
    assert cmds[-1].kind == "avatar_off" and cmds[-1].tick == 20 + 247  # 247 m at 1 m a tick
    mid = cmds[100].pose  # 10 s in: 100 m along the first leg
    assert mid is not None and mid[0] == pytest.approx(150.0) and mid[2] == pytest.approx(0.0)
    turn = cmds[210].pose  # past the corner, heading south (down the page)
    assert turn is not None and turn[2] == pytest.approx(-np.pi / 2)
    # the same Command objects drive a world as when a client sends them
    a, b = _world(), _world()
    for w, source in ((a, cmds), (b, [simrun.Command(c.tick, c.kind, c.car, c.value, c.pose)
                                       for c in cmds])):  # fmt: skip
        by_tick = {c.tick: [c] for c in source}
        for _ in range(120):
            simrun._apply(w, by_tick)
            w.step()
    assert a.sim_sha256 == b.sim_sha256 and len(a.avatar) == 1
    for bad in ([(0.0, 0.0)], [(0.0, 0.0), (0.0, 0.0)]):
        with pytest.raises(simrun.RunError):
            simrun.avatar_path(bad, 5.0, 0, 10)
    with pytest.raises(simrun.RunError):
        simrun.avatar_path(path, 0.0, 0, 10)
