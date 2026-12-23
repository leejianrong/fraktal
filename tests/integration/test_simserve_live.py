"""A live session over a real WebSocket on localhost (FRK-197)."""

import asyncio
import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString
from websockets.asyncio.client import connect

from fraktal import agents, markings, sim, simrun, simserve

BOUNDS = (0.0, 0.0, 500.0, 500.0)
LINES = [
    markings.RoadLine([(0, 250), (500, 250)], 12.0, "arterial"),
    markings.RoadLine([(250, 0), (250, 250)], 6.0, "local"),
    markings.RoadLine([(250, 250), (250, 500)], 6.0, "local"),
]
ROADS = gpd.GeoDataFrame(
    {"road_class": [r.road_class for r in LINES], "width_m": [r.width_m for r in LINES],
     "bridge": [0.0] * 3},
    geometry=[LineString(r.xy) for r in LINES],
)  # fmt: skip
GRAPH = agents.build_graph(ROADS, BOUNDS)
ZEBRAS = markings.zebra_crossings(LINES, "manila_quezon")
CONFIG = sim.SimConfig(
    traffic=agents.TrafficConfig(cars_per_km=30.0), people_per_km=40.0, duration_s=60.0
)


pytestmark = pytest.mark.integration


async def _session(out: Path, client: Any, max_ticks: int = 120) -> dict[str, Any]:
    """Serve a session on a free port and run ``client(url)`` against it; returns run.json."""
    writer = simrun.RunWriter(GRAPH, 5, CONFIG, out, ZEBRAS, checkpoint_every=50)
    session = simserve.Session(writer, tick_s=0.002, max_ticks=max_ticks)
    ready: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    task = asyncio.ensure_future(
        simserve.serve_session(session, on_ready=lambda port: ready.set_result(port))
    )
    port = await ready
    await asyncio.wait_for(client(f"ws://127.0.0.1:{port}"), timeout=30)
    return await asyncio.wait_for(task, timeout=30)


def test_a_client_gets_snapshots_sends_a_command_and_the_session_replays(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    async def client(url: str) -> None:
        async with connect(url) as ws:
            hello = json.loads(await ws.recv())["hello"]
            frames: list[dict[str, Any]] = []
            while len(frames) < 10:
                msg = await ws.recv()
                assert isinstance(msg, bytes)
                frames.append(simserve.decode_snapshot(msg))
            await ws.send(json.dumps({"kind": "speed_factor", "car": "car-0001", "value": 0.0}))
            reply = None
            while reply is None:
                msg = await ws.recv()
                if isinstance(msg, str):
                    reply = json.loads(msg)
                else:
                    frames.append(simserve.decode_snapshot(msg))
            seen.update(hello=hello, frames=frames, reply=reply)
            with pytest.raises(Exception):  # noqa: B017, PT011 - closed when the session ends
                while True:
                    await ws.recv()

    record = asyncio.run(_session(tmp_path / "run", client))
    hello, frames, reply = seen["hello"], seen["frames"], seen["reply"]
    assert hello["cars"] == frames[0]["cars"]["x"].size > 5 and hello["people"] > 5
    ticks = [f["tick"] for f in frames]
    assert ticks == list(range(ticks[0], ticks[0] + len(ticks)))  # every tick, in order
    first = frames[0]
    assert np.isfinite(first["cars"]["x"]).all() and np.isfinite(first["people"]["y"]).all()
    assert first["cars"]["x"].min() > -60 and first["cars"]["x"].max() < 560
    ack = reply["ack"]
    assert ack["car"] == "car-0001" and ack["tick"] >= ticks[9] + simserve.COMMAND_LEAD_TICKS
    log = [json.loads(x) for x in (tmp_path / "run" / "commands.jsonl").read_text().splitlines()]
    assert log == [ack]  # the acknowledged command is in the log
    assert record["ticks"] == 120 and record["commands_sha256"]
    # a live session is an ordinary run: it replays to the same hash, command included
    assert (
        simrun.replay(GRAPH, tmp_path / "run", crossings=ZEBRAS)["sim_sha256"]
        == (record["sim_sha256"])
    )


def test_bad_messages_are_answered_with_errors_and_leave_the_log_alone(tmp_path: Path) -> None:
    replies: list[dict[str, Any]] = []

    async def client(url: str) -> None:
        async with connect(url) as ws:
            await ws.recv()
            for message in (
                "not json",
                json.dumps({"kind": "teleport", "car": "car-0000", "value": 1}),
                json.dumps({"kind": "speed_factor", "car": "car-9999", "value": 1}),
                json.dumps({"kind": "speed_factor", "car": "car-0000", "value": 9}),
                json.dumps({"kind": "speed_factor", "car": "car-0000"}),
                b"\x00\x01",
            ):
                await ws.send(message)
                while True:
                    reply = await ws.recv()
                    if isinstance(reply, str):
                        replies.append(json.loads(reply))
                        break

    asyncio.run(_session(tmp_path / "run", client, max_ticks=300))
    assert len(replies) == 6 and all("error" in r for r in replies)
    assert (tmp_path / "run" / "commands.jsonl").read_text() == ""
    assert simrun.replay(GRAPH, tmp_path / "run", crossings=ZEBRAS)["ok"]


def test_every_client_gets_the_frames_and_the_world_waits_for_the_first(tmp_path: Path) -> None:
    got: list[list[int]] = []

    async def client(url: str) -> None:
        async def watch() -> list[int]:
            async with connect(url) as ws:
                await ws.recv()
                ticks: list[int] = []
                while len(ticks) < 5:
                    msg = await ws.recv()
                    if isinstance(msg, bytes):
                        ticks.append(simserve.decode_snapshot(msg)["tick"])
                return ticks

        got.extend(await asyncio.gather(watch(), watch()))

    record = asyncio.run(_session(tmp_path / "run", client, max_ticks=60))
    assert len(got) == 2 and all(len(t) == 5 for t in got)
    assert min(t[0] for t in got) == 1  # the world had not stepped before the first client came
    assert record["ticks"] == 60  # and it ran to its limit


def test_one_client_drives_the_avatar_and_it_goes_when_they_leave(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    async def client(url: str) -> None:
        pose = {"kind": "avatar", "x": 120.0, "y": 247.0, "heading": 0.0, "speed": 6.0}

        async def reply(ws: Any, message: dict[str, Any]) -> dict[str, Any]:
            await ws.send(json.dumps(message))
            while True:
                msg = await ws.recv()
                if isinstance(msg, str):
                    return json.loads(msg)  # type: ignore[no-any-return]

        async with connect(url) as first, connect(url) as second:
            await first.recv()
            await second.recv()
            seen["first"] = await reply(first, pose)
            seen["second"] = await reply(second, {**pose, "x": 5.0})  # not theirs to drive
            seen["move"] = await reply(first, {**pose, "x": 125.0})
            seen["bad"] = await reply(first, {**pose, "speed": -1.0})
        await asyncio.sleep(0.05)  # the first client has left: the car goes with them

    record = asyncio.run(_session(tmp_path / "run", client, max_ticks=400))
    assert seen["first"]["ack"]["x"] == 120.0 and seen["first"]["ack"]["car"] == "player"
    assert "another client" in seen["second"]["error"]
    assert seen["move"]["ack"]["x"] == 125.0 and "error" in seen["bad"]
    kinds = [
        json.loads(x)["kind"]
        for x in (tmp_path / "run" / "commands.jsonl").read_text().splitlines()
    ]
    assert kinds == ["avatar", "avatar", "avatar_off"]
    assert (
        simrun.replay(GRAPH, tmp_path / "run", crossings=ZEBRAS)["sim_sha256"]
        == (record["sim_sha256"])
    )


def test_the_sim_serve_command_runs_a_session_that_sim_replay_accepts(tmp_path: Path) -> None:
    import socket
    import subprocess
    import sys
    import time

    from websockets.sync.client import connect as connect_sync

    from fraktal import biomes
    from fraktal.procedural import generate_world

    center = (32.55, 15.64)
    world, out = tmp_path / "w", tmp_path / "run"
    generate_world(world, center, 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    where = ["--center", str(center[0]), str(center[1]), "--size-m", "800", "--seed", "4"]
    server = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-serve", str(world), *where, "--out", str(out),
         "--duration-s", "6", "--cars-per-km", "20", "--people-per-km", "40", "--port", str(port),
         "--tick-s", "0.005", "--json"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        ws = None
        for _ in range(100):  # the process builds the world first
            try:
                ws = connect_sync(f"ws://127.0.0.1:{port}")
                break
            except OSError:
                time.sleep(0.2)
        assert ws is not None, "the server never listened"
        with ws:
            assert json.loads(ws.recv())["hello"]["cars"] > 3
            ws.send(json.dumps({"kind": "speed_factor", "car": "car-0000", "value": 0.2}))
            acked, frames = None, 0
            try:
                while True:
                    msg = ws.recv(timeout=30)
                    if isinstance(msg, bytes):
                        frames += 1
                    else:
                        acked = json.loads(msg)
            except Exception:  # noqa: BLE001 - closed when the session reaches its last tick
                pass
        out_text, err_text = server.communicate(timeout=60)
    finally:
        server.kill()
    assert acked is not None and "ack" in acked and frames > 20, err_text
    assert json.loads(out_text)["data"]["ticks"] == 60
    assert "sim_serve_listening" in err_text  # progress goes to stderr, the result to stdout
    replay = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-replay", str(world), str(out), "--json"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert replay.returncode == 0, replay.stderr
    assert (
        json.loads(replay.stdout)["data"]["sim_sha256"]
        == json.loads(out_text)["data"]["sim_sha256"]
    )
