"""`sim-host` with real `sim-serve` children: 10 Hz each, one past the cap refused (FRK-204)."""

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from websockets.asyncio.client import connect

from fraktal import biomes
from fraktal.procedural import generate_world

pytestmark = pytest.mark.integration


def test_three_visitors_run_at_10_hz_the_fourth_is_refused_and_a_quiet_one_is_reaped(
    tmp_path: Path,
) -> None:
    world = tmp_path / "w"
    generate_world(world, (104.0, 1.5), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    host = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-host", str(world), "--port", str(port),
         "--capacity", "3", "--idle-s", "8", "--size-m", "300", "--json"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )  # fmt: skip

    async def visitors() -> tuple[list[float], dict[str, object], dict[str, str]]:
        url = f"ws://127.0.0.1:{port}"
        for _ in range(
            60
        ):  # the host is listening once the port accepts (no visit: that takes a place)
            try:
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                break
            except OSError:
                await asyncio.sleep(0.5)
        await asyncio.sleep(1)

        async def watch() -> float:
            ws = await connect(url, max_size=None)
            frames, start = 0, 0.0
            async with asyncio.timeout(60):
                async for m in ws:
                    if isinstance(m, bytes):
                        frames += 1
                        if frames == 1:
                            start = time.monotonic()
                        if time.monotonic() - start >= 6:
                            break
            await ws.close()
            return frames / (time.monotonic() - start)

        async def quiet() -> dict[str, str]:
            ws = await connect(url)
            async with asyncio.timeout(60):
                async for m in ws:
                    if isinstance(m, str) and "closing" in m:
                        return dict(json.loads(m))
            return {}

        async def late() -> dict[str, object]:
            await asyncio.sleep(3)  # all three places are taken by now
            ws = await connect(url)
            return dict(json.loads(await ws.recv()))

        # two watchers and a quiet one fill the three places
        rates_task = asyncio.gather(watch(), watch())
        quiet_task = asyncio.ensure_future(quiet())
        refusal = await late()
        rates = await rates_task
        return list(rates), refusal, await quiet_task

    try:
        rates, refusal, reaped = asyncio.run(visitors())
    finally:
        host.terminate()
        out, _ = host.communicate(timeout=60)
    assert all(r > 9.0 for r in rates), rates
    assert refusal["refused"] == "busy" and refusal["capacity"] == 3
    assert reaped == {"closing": "idle"}
    counts = json.loads(out)["data"]
    assert counts["refused"] >= 1 and counts["reaped_idle"] == 1 and counts["active"] == 0
