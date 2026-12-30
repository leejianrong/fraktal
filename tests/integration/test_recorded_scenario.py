"""A recorded model-agents session plays back with no server and no agent (FRK-205, FRK-206)."""

import asyncio
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from websockets.asyncio.client import connect

from fraktal import biomes
from fraktal.procedural import generate_world

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
# The run's hash. It is the same on every machine (FRK-209: the C library's hypot and atan2 used to
# differ in the last bit between glibc versions, which gave CI another hash; detmath fixed that).
# It changes when the sim's rules change: then rerun the scenario and update it with the plan doc.
RECORDED_HASH = "df8bfb09a17419faa7d5dda00da4d1309090fb0454cf62006cb257805efd898e"


def test_the_recorded_scenario_reproduces_the_recorded_run_and_a_live_session_uses_it(
    tmp_path: Path,
) -> None:
    world = tmp_path / "w"
    generate_world(world, (104.0, 1.5), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    scenario = ROOT / "scenarios/heroes_recorded.yaml"
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-scenario", str(world), str(scenario),
         "--out", str(tmp_path / "run"), "--json"],
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)["data"]
    assert data["metrics"]["model_calls"] == 24
    recorded = (ROOT / "scenarios/recordings/heroes_semula/decisions.jsonl").read_text()
    played = (tmp_path / "run/decisions.jsonl").read_text()
    # the same walkers, ticks and raw answers (what is applied is checked against each world)
    keep = ("tick", "agent", "raw")
    assert [{k: json.loads(x)[k] for k in keep} for x in played.splitlines()] == [
        {k: json.loads(x)[k] for k in keep} for x in recorded.splitlines()
    ]
    assert data["sim_sha256"] == RECORDED_HASH

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    serve = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-serve", str(world), "--scenario", str(scenario),
         "--out", str(tmp_path / "live"), "--port", str(port), "--tick-s", "0.0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip

    async def watch() -> int:
        for _ in range(60):  # the server builds its world before it listens
            try:
                ws = await connect(f"ws://127.0.0.1:{port}", max_size=None)
                break
            except OSError:
                await asyncio.sleep(0.5)
        frames = 0
        async for message in ws:
            frames += isinstance(message, bytes)
            if frames >= 1200:  # the scenario's whole length
                break
        await ws.close()
        return frames

    try:
        asyncio.run(asyncio.wait_for(watch(), 120))
        serve.wait(timeout=60)
    finally:
        if serve.poll() is None:
            serve.terminate()
            serve.wait(timeout=30)
    live = tmp_path / "live"
    assert (live / "decisions.jsonl").read_text() == played  # a live session, the same decisions
    replay = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-replay", str(world), str(live), "--json"],
        capture_output=True, text=True, timeout=300, check=False,
    )  # fmt: skip
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["data"]["sim_sha256"] == data["sim_sha256"]
