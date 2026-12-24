"""The session gateway: a cap with a polite refusal, idle reaping, a child per visitor (FRK-204)."""

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from fraktal.simhost import TRY_AGAIN_LATER, Host, HostConfig, serve_host

# A stand-in for `fraktal sim-serve`: says hello, answers every message with an ack, prints the
# line the gateway waits for, and records that it started and stopped.
CHILD = """
import asyncio, json, signal, sys
from pathlib import Path
from websockets.asyncio.server import serve

port, run = int(sys.argv[1]), Path(sys.argv[2])
run.parent.mkdir(parents=True, exist_ok=True)
(run.parent / "started").write_text("1")

async def handler(ws):
    await ws.send(json.dumps({"hello": {"format": "fraktal-sim-1"}}))
    async for m in ws:
        await ws.send(json.dumps({"ack": m}))

async def main():
    stop = asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    async with serve(handler, "127.0.0.1", port):
        print('fraktal-log {"event": "sim_serve_listening"}', file=sys.stderr, flush=True)
        await stop.wait()

asyncio.run(main())
"""


def _argv(tmp_path: Path):  # type: ignore[no-untyped-def]
    script = tmp_path / "child.py"
    script.write_text(CHILD)
    return lambda port, run: [sys.executable, str(script), str(port), str(run)]


async def _with_host(tmp_path: Path, config: HostConfig):  # type: ignore[no-untyped-def]
    host = Host(config, _argv(tmp_path))
    stop, ready = asyncio.Event(), asyncio.Future[int]()
    task = asyncio.ensure_future(
        serve_host(host, "127.0.0.1", 0, stop=stop, on_ready=lambda p: ready.set_result(p))
    )
    return host, stop, task, await ready


async def _hello(url: str):  # type: ignore[no-untyped-def]
    ws = await connect(url)
    assert json.loads(await ws.recv())["status"] == "starting"
    assert "hello" in json.loads(await ws.recv())
    return ws


def test_visitors_get_a_child_each_and_the_one_past_the_cap_is_refused_politely(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        host, stop, task, port = await _with_host(tmp_path, HostConfig(capacity=3, idle_s=60))
        url = f"ws://127.0.0.1:{port}"
        visitors = [await _hello(url) for _ in range(3)]
        for k, ws in enumerate(visitors):  # each talks to its own child
            await ws.send(json.dumps({"kind": "ping", "n": k}))
            assert json.loads(json.loads(await ws.recv())["ack"])["n"] == k
        assert host.status()["active"] == 3
        late = await connect(url)
        refusal = json.loads(await late.recv())
        assert refusal == {"refused": "busy", "capacity": 3, "retry_after_s": 30}
        with pytest.raises(ConnectionClosed) as closed:
            await late.recv()
        assert closed.value.rcvd is not None and closed.value.rcvd.code == TRY_AGAIN_LATER
        assert host.status()["refused"] == 1 and host.status()["active"] == 3
        await visitors[0].close()  # a place frees up and the next visitor is served
        for _ in range(100):
            if host.status()["active"] == 2:
                break
            await asyncio.sleep(0.1)
        again = await _hello(url)
        await again.close()
        for ws in visitors[1:]:
            await ws.close()
        stop.set()
        counts = await asyncio.wait_for(task, 30)
        assert counts["served"] == 4 and counts["refused"] == 1 and counts["active"] == 0

    asyncio.run(scenario())


def test_a_rush_cannot_overshoot_the_cap(tmp_path: Path) -> None:
    async def scenario() -> None:
        host, stop, task, port = await _with_host(tmp_path, HostConfig(capacity=2, idle_s=60))
        url = f"ws://127.0.0.1:{port}"

        async def visit() -> str:
            ws = await connect(url)
            first = json.loads(await ws.recv())
            if "refused" in first:
                return "refused"
            await asyncio.sleep(1.0)
            await ws.close()
            return "served"

        results = await asyncio.gather(*(visit() for _ in range(8)))
        assert results.count("served") == 2 and results.count("refused") == 6
        stop.set()
        await asyncio.wait_for(task, 30)

    asyncio.run(scenario())


def test_quiet_sessions_are_reaped_and_their_child_and_files_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    async def scenario() -> None:
        cfg = HostConfig(capacity=2, idle_s=1.5, max_s=60)
        host, stop, task, port = await _with_host(tmp_path, cfg)
        url = f"ws://127.0.0.1:{port}"
        quiet, lively = await _hello(url), await _hello(url)
        t0 = time.monotonic()
        closing = None
        while closing is None and time.monotonic() - t0 < 20:
            await lively.send(json.dumps({"kind": "ping"}))  # one keeps saying it is there
            await asyncio.sleep(0.4)
            if host.status()["reaped_idle"]:
                closing = json.loads(await asyncio.wait_for(quiet.recv(), 5))
        assert closing == {"closing": "idle"}
        assert host.status()["reaped_idle"] == 1
        assert json.loads(await lively.recv())  # the lively one is still served
        for _ in range(50):
            if host.status()["active"] == 1:
                break
            await asyncio.sleep(0.1)
        assert host.status()["active"] == 1
        assert len(list(scratch.iterdir())) == 1  # the quiet one's directory is gone
        await lively.close()
        stop.set()
        await asyncio.wait_for(task, 30)
        assert list(scratch.iterdir()) == []  # and so is the other's

    asyncio.run(scenario())


def test_a_session_has_a_time_limit_and_a_stopping_host_closes_politely(tmp_path: Path) -> None:
    async def scenario() -> None:
        cfg = HostConfig(capacity=2, idle_s=60, max_s=2.0)
        host, stop, task, port = await _with_host(tmp_path, cfg)
        ws = await _hello(f"ws://127.0.0.1:{port}")
        got = []
        with pytest.raises(ConnectionClosed):
            while True:
                got.append(json.loads(await asyncio.wait_for(ws.recv(), 10)))
        assert {"closing": "time_limit"} in got and host.status()["reaped_time"] == 1
        other = await _hello(f"ws://127.0.0.1:{port}")
        stop.set()
        assert json.loads(await asyncio.wait_for(other.recv(), 10)) == {
            "closing": "server_stopping"
        }
        await asyncio.wait_for(task, 30)

    asyncio.run(scenario())


def test_a_child_that_never_listens_ends_the_session_not_the_host(tmp_path: Path) -> None:
    async def scenario() -> None:
        bad = Host(
            HostConfig(capacity=2, start_timeout_s=3.0),
            lambda port, run: [sys.executable, "-c", "import sys; sys.exit(3)"],
        )
        stop, ready = asyncio.Event(), asyncio.Future[int]()
        task = asyncio.ensure_future(
            serve_host(bad, "127.0.0.1", 0, stop=stop, on_ready=lambda p: ready.set_result(p))
        )
        port = await ready
        ws = await connect(f"ws://127.0.0.1:{port}")
        seen = []
        with pytest.raises(ConnectionClosed):
            while True:
                seen.append(json.loads(await asyncio.wait_for(ws.recv(), 10)))
        assert {"closing": "child_exited"} in seen
        for _ in range(50):  # the place is given back once the cleanup is done
            if bad.status()["active"] == 0:
                break
            await asyncio.sleep(0.1)
        assert bad.status()["active"] == 0
        stop.set()
        await asyncio.wait_for(task, 30)

    asyncio.run(scenario())
