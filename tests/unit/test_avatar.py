"""The player's car as an avatar: traffic and walkers react to it, and it replays (FRK-184)."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, sim, simrun, walknet

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {"road_class": ["arterial"], "width_m": [12.0], "bridge": [0.0]},
    geometry=[LineString([(0, 250), (600, 250)])],
)
ZEBRA = markings.Zebra(300.0, 250.0, 1.0, 0.0, 12.0, "arterial")
GRAPH = agents.build_graph(STREET, BOUNDS)


def _world() -> sim.World:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=2.0), people_per_km=2.0, stops_per_min=0.0
    )
    return sim.World(GRAPH, 5, config, [ZEBRA])


def _eastbound(world: sim.World) -> int:
    _, _, head = world.car_positions()
    return int(np.flatnonzero(np.cos(head) > 0.5)[0])


def _car_east_world() -> tuple[sim.World, int]:
    w = _world()
    i = _eastbound(w)
    w.s[i], w.v[i] = 150.0, 10.0
    return w, i


def test_a_car_stops_behind_the_players_car_and_not_without_it() -> None:
    free, i = _car_east_world()
    free.step(400)
    held, _ = _car_east_world()
    x, y, _ = held.car_positions()
    held.set_avatar(250.0, float(y[i]), 0.0, 0.0)  # parked in the car's lane
    held.step(400)
    hx, _, _ = held.car_positions()
    fx, _, _ = free.car_positions()
    assert fx[i] > 300 and hx[i] < 250.0 - 4.5 and held.v[i] < 0.2
    assert hx[i] > 250.0 - 15.0  # it came up close, it did not stop miles away


def test_a_person_waits_for_the_players_car_then_steps_out_when_it_can_stop() -> None:
    w = _world()
    assert w.net is not None
    cross = int(np.flatnonzero(w.net.arc_kind == walknet.CROSS)[0])
    node = w.net.arc_to[w.net.arc_rev[cross]]
    kerb = int(np.flatnonzero((w.net.arc_to == node) & (w.net.arc_kind == walknet.WALK))[0])
    w.p_arc[0], w.p_pos[0], w.p_next[0] = kerb, w.net.arc_len[kerb], cross
    w.v[:] = 0.0
    w.s[:] = 5.0  # the real cars are well away from the crossing
    w.set_avatar(270.0, 247.0, 0.0, 10.0)  # 30 m short, moving: too close to be polite
    w.step(70)
    assert w.p_arc[0] == kerb and w.p_next[0] == cross  # still waiting at 7 s
    w.step(30)
    assert w.p_arc[0] == cross  # at 8 s they step out into a gap a car can still stop in


def test_the_avatar_is_part_of_the_state_hash_and_the_checkpoint() -> None:
    a, b = _world(), _world()
    a.set_avatar(100.0, 247.0, 0.0, 5.0)
    a.step(20)
    b.step(20)
    assert a.sim_sha256 != b.sim_sha256
    c = _world()
    c.restore(a.checkpoint())
    assert np.array_equal(c.avatar, a.avatar) and c.sim_sha256 == a.sim_sha256
    a.clear_avatar()
    assert a.avatar.shape == (0, 4)
    with pytest.raises(agents.AgentError, match="finite"):
        a.set_avatar(float("nan"), 0.0, 0.0, 1.0)
    with pytest.raises(agents.AgentError, match="speed"):
        a.set_avatar(0.0, 0.0, 0.0, 500.0)


def test_a_run_with_avatar_commands_replays_and_bad_ones_are_named(tmp_path: Path) -> None:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=20.0), people_per_km=20.0, duration_s=30.0
    )
    commands = [
        simrun.Command(t, "avatar", simrun.AVATAR, pose=(100.0 + t * 0.5, 247.0, 0.0, 5.0))
        for t in range(10, 200, 10)
    ] + [simrun.Command(250, "avatar_off", simrun.AVATAR)]
    record = simrun.run(GRAPH, 5, config, 300, tmp_path / "r", commands=commands, crossings=[ZEBRA])
    lines = [json.loads(x) for x in (tmp_path / "r" / "commands.jsonl").read_text().splitlines()]
    assert lines[0] == {"tick": 10, "kind": "avatar", "car": "player",
                        "x": 105.0, "y": 247.0, "heading": 0.0, "speed": 5.0}  # fmt: skip
    assert lines[-1] == {"tick": 250, "kind": "avatar_off", "car": "player"}
    assert (
        simrun.replay(GRAPH, tmp_path / "r", crossings=[ZEBRA])["sim_sha256"]
        == record["sim_sha256"]
    )
    plain = simrun.run(GRAPH, 5, config, 300, tmp_path / "p", crossings=[ZEBRA])
    assert plain["sim_sha256"] != record["sim_sha256"]  # the player changed the run
    ids = ["car-0000"]
    ok = {"tick": 1, "kind": "avatar", "car": "player", "x": 1, "y": 1, "heading": 0, "speed": 1}
    cases = [
        ({**ok, "car": "car-0000"}, "avatar is called"),
        ({k: v for k, v in ok.items() if k != "speed"}, "not a command"),
        ({**ok, "x": float("inf")}, "finite"),
        ({**ok, "speed": -3}, "finite"),
    ]
    for bad, message in cases:
        with pytest.raises(simrun.RunError, match=message):
            simrun.parse_commands(json.dumps(bad), ids, 10)
