from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, sim, simserve

BOUNDS = (0.0, 0.0, 500.0, 500.0)
LINES = [
    markings.RoadLine([(0, 250), (500, 250)], 12.0, "arterial"),
    markings.RoadLine([(250, 0), (250, 250)], 6.0, "local"),
]
ROADS = gpd.GeoDataFrame(
    {"road_class": [r.road_class for r in LINES], "width_m": [r.width_m for r in LINES],
     "bridge": [0.0] * 2},
    geometry=[LineString(r.xy) for r in LINES],
)  # fmt: skip
GRAPH = agents.build_graph(ROADS, BOUNDS)
ZEBRAS = markings.zebra_crossings(LINES, "manila_quezon")
CONFIG = sim.SimConfig(
    traffic=agents.TrafficConfig(cars_per_km=30.0), people_per_km=40.0, duration_s=60.0
)


def test_the_snapshot_frame_round_trips_and_a_bad_frame_is_refused() -> None:
    world = sim.World(GRAPH, 5, CONFIG, ZEBRAS)
    world.step(3)
    frame = simserve.decode_snapshot(simserve.encode_snapshot(world))
    assert frame["tick"] == 3 and len(frame["cars"]["x"]) == len(world.ids)
    assert np.allclose(frame["cars"]["x"], world.snapshot()["x"], atol=1e-3)
    assert np.allclose(frame["people"]["speed"], world.people_snapshot()["speed"], atol=1e-4)
    with pytest.raises(ValueError, match="not a snapshot"):
        simserve.decode_snapshot(b"XXXX" + bytes(12))
    with pytest.raises(ValueError, match="not a snapshot"):
        simserve.decode_snapshot(simserve.encode_snapshot(world)[:-4])


def test_a_session_with_model_agents_logs_their_decisions_and_replays(tmp_path: Path) -> None:
    import asyncio

    from fraktal import mind, simrun

    world = sim.World(GRAPH, 5, CONFIG, ZEBRAS)
    alone = [p for k, p in enumerate(world.people_ids) if world.p_lead[k] < 0][:2]
    assert alone, "the tile has walkers who walk on their own"
    out = tmp_path / "live"
    writer = simrun.RunWriter(GRAPH, 5, CONFIG, out, ZEBRAS, checkpoint_every=300)
    cfg = mind.MindConfig(tuple(alone), period_s=2.0, calls_per_s=5.0, total_calls=50)
    session = simserve.Session(
        writer, tick_s=0.0, max_ticks=300, wait_for_client=False,
        mind=mind.Mind(cfg, mind.ScriptedModel()),
    )  # fmt: skip

    async def go() -> None:
        stop = asyncio.Event()
        await session.run(stop)

    try:
        asyncio.run(go())
        record = writer.finish()
    finally:
        writer.close()
    lines = (out / "decisions.jsonl").read_text().splitlines()
    assert len(lines) >= 2 * 10  # two walkers asked every 2 s for 30 s, less the budget's start
    assert simrun.replay(GRAPH, out, crossings=ZEBRAS)["sim_sha256"] == record["sim_sha256"]
