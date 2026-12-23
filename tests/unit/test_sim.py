import dataclasses
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, sim
from fraktal.kernels import simrng, simstep, traffic

BOUNDS = (0.0, 0.0, 500.0, 500.0)
CROSS = gpd.GeoDataFrame(  # an arterial east to west and a local road across it
    {
        "road_class": ["arterial", "local", "local"],
        "width_m": [12.0, 6.0, 6.0],
        "bridge": [0.0] * 3,
    },
    geometry=[
        LineString([(0, 250), (500, 250)]),
        LineString([(250, 0), (250, 250)]),
        LineString([(250, 250), (250, 500)]),
    ],
)

CFG = sim.SimConfig(traffic=agents.TrafficConfig(cars_per_km=40.0), duration_s=120.0)


def _world(seed: int = 3, config: sim.SimConfig = CFG) -> sim.World:
    return sim.World(agents.build_graph(CROSS, BOUNDS), seed, config)


def _splitmix_reference(key: int, agent: int, tick: int, purpose: int) -> float:
    """The same hash in plain Python integers: an independent check of the numba kernel."""
    mask = (1 << 64) - 1

    def mix(z: int) -> int:
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return z ^ (z >> 31)

    g = 0x9E3779B97F4A7C15
    h = mix((key + g) & mask)
    for x in (agent, tick, purpose):
        h = mix(h ^ mix((x + g) & mask))
    return (h >> 11) / 2**53


def test_golden_uniform_draws_match_a_plain_python_reference() -> None:
    u = simrng.uniform(12345, np.arange(5), 9, 1)
    assert u.tolist() == [  # golden: a Rust or C++ port must give these exact doubles
        0.05902446409130213, 0.8876185390334507, 0.6722070687301978,
        0.5988061184811495, 0.32207264438855765,
    ]  # fmt: skip
    assert u.tolist() == [_splitmix_reference(12345, a, 9, 1) for a in range(5)]


def test_a_draw_does_not_depend_on_which_other_cars_are_asked_for() -> None:
    whole = simrng.uniform(99, np.arange(50), 4, 2)
    alone = simrng.uniform(99, np.array([17]), 4, 2)
    shuffled = simrng.uniform(99, np.array([40, 17, 3]), 4, 2)
    assert alone[0] == whole[17] == shuffled[1]
    assert (whole >= 0).all() and (whole < 1).all()
    assert simrng.uniform(99, np.arange(5), 5, 2).tolist() != whole[:5].tolist()  # tick matters
    assert simrng.uniform(99, np.arange(5), 4, 3).tolist() != whole[:5].tolist()  # so does purpose


def _flat(xy: np.ndarray, head: np.ndarray, rank: np.ndarray, profile: np.ndarray):  # type: ignore[no-untyped-def]
    n, length = profile.shape
    off = np.arange(n + 1) * length
    return off, xy.reshape(-1, 2), head.ravel(), profile.ravel(), rank.ravel()


def test_the_step_matches_the_all_pairs_kernel_it_was_moved_from() -> None:
    """Two roads crossing, 12 cars each way: same cars, same rule, so the same distances."""
    length, n = 300, 24
    xy = np.zeros((n, length, 2))
    head = np.zeros((n, length))
    rank = np.zeros((n, length))
    xy[:12, :, 0] = np.arange(length)  # eastbound along y = 0
    xy[12:, :, 1] = np.arange(length)  # northbound along x = 0, so the roads cross at the origin
    xy[:12, :, 1] = 0.0
    xy[12:, :, 0] = 0.0
    xy[:12, :, 0] -= 150.0
    xy[12:, :, 1] -= 150.0
    head[12:] = np.pi / 2
    rank[:12] = 1.0
    cap = np.full((n, length), 12.0)
    profile = traffic.braking_profile(cap, 1.0, 2.8)
    s0 = np.concatenate([np.arange(12) * 14.0, np.arange(12) * 14.0 + 3.0])
    v0 = np.full(n, 8.0)
    lens = np.full(n, float(length))
    kw: dict[str, Any] = dict(accel=2.5, comfort_brake=2.5, max_brake=7.0, dt=0.1)
    ref_s, ref_v = traffic.simulate_interacting(
        profile,
        xy,
        head,
        rank,
        lens,
        1.0,
        s0,
        v0,
        steps=400,
        **kw,
    )
    off, rxy, rhead, rprof, rrank = _flat(xy, head, rank, profile)
    s, v, waited = s0.copy(), v0.copy(), np.zeros(n)
    patience = np.full(n, 5.0)
    for _ in range(400):
        simstep.step_cars(
            s, v, waited, patience, np.ones(n), off, rxy, rhead, rprof, rrank, lens, ds=1.0, **kw
        )
    assert np.abs(s - ref_s[:, -1]).max() < 1e-6
    assert np.abs(v - ref_v[:, -1]).max() < 1e-6
    assert (
        ref_v[:, -1].min() < ref_v[:, 0].min() + 8.0 and np.ptp(ref_v[:, 100]) > 1.0
    )  # it did interact


def test_bad_input_to_the_step_is_refused() -> None:
    z = np.zeros(2)
    with pytest.raises(ValueError, match="one entry per car"):
        simstep.step_cars(z, z, z, z, z, np.zeros(2, dtype=np.int64), np.zeros((2, 2)), z, z, z, z,
                          ds=1.0, dt=0.1, accel=1.0, comfort_brake=1.0, max_brake=1.0)  # fmt: skip


def test_same_seed_same_hash_and_a_different_seed_differs() -> None:
    a, b, c = _world(3), _world(3), _world(4)
    for w in (a, b, c):
        w.step(300)
    assert len(a.ids) >= 30 and a.sim_sha256 == b.sim_sha256 != c.sim_sha256
    assert np.array_equal(a.s, b.s)


def test_a_stopped_and_resumed_run_gives_the_same_hash() -> None:
    whole = _world()
    whole.step(400)
    first = _world()
    first.step(150)
    saved = first.checkpoint()
    resumed = _world()  # a fresh process: routes are rebuilt from (graph, seed, config)
    resumed.restore(saved)
    resumed.step(250)
    assert resumed.tick == 400 and resumed.sim_sha256 == whole.sim_sha256
    assert np.array_equal(resumed.s, whole.s)
    with pytest.raises(agents.AgentError, match="different number"):
        sim.World(agents.build_graph(CROSS, BOUNDS), 3, dataclasses.replace(
            CFG, traffic=agents.TrafficConfig(cars_per_km=10.0))).restore(saved)  # fmt: skip


def test_a_five_minute_busy_run_has_no_rear_end_overlaps_and_cars_keep_moving() -> None:
    w = _world()
    closest = np.inf
    for _ in range(300):  # 5 minutes, sampled every second
        w.step(10)
        p = w.snapshot()
        d = np.stack([p["x"], p["y"]], axis=1)
        delta = d[None] - d[:, None]
        fwd = np.stack([np.cos(p["heading"]), np.sin(p["heading"])], axis=1)
        along = np.einsum("ijk,ik->ij", delta, fwd)
        across = np.abs(delta[:, :, 0] * fwd[:, None, 1] - delta[:, :, 1] * fwd[:, None, 0])
        same = np.cos(p["heading"][None] - p["heading"][:, None]) > 0.9
        behind = same & (along > 0) & (across < 1.5)
        if behind.any():
            closest = min(closest, along[behind].min())
    assert closest > 1.5  # a car is never inside the car in front (bumper to bumper is ~4.5 m)
    assert w.v.mean() > 1.0


def test_snapshot_gives_positions_inside_the_world() -> None:
    w = _world()
    w.step(50)
    p = w.snapshot()
    assert set(p) == {"x", "y", "heading", "speed"} and len(p["x"]) == len(w.ids)
    assert (np.abs(p["heading"]) <= np.pi + 1e-9).all()
    assert p["x"].min() > -60 and p["x"].max() < 560  # roads end at the tile edge or just past it


def test_an_empty_world_steps() -> None:
    w = sim.World(agents.build_graph(CROSS, BOUNDS), 1, sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=0.0)))  # fmt: skip
    w.step(5)
    assert w.ids == [] and w.tick == 5 and w.snapshot()["x"].size == 0
