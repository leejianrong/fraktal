"""A gateway that gives each visitor their own simulation process (FRK-204, ADR-0016).

Visitors connect to one WebSocket port. If fewer than ``capacity`` sessions are running, the gateway
starts a child process for the visitor (by default ``fraktal sim-serve`` on a free local port) and
relays messages both ways; otherwise it says so politely (a ``refused`` message, then close code
1013 "try again later") and nothing is started. A session ends, and its child is stopped and its run
directory removed, when the visitor leaves, when no message has come from them for ``idle_s``
(viewers send a ``ping`` every few seconds), or after ``max_s`` in all.

The gateway is plumbing: it reads no frame, holds no world and has no model. The child is the only
thing that steps a simulation, so one visitor cannot slow another beyond sharing the machine.
Replay-only models are a property of the child's scenario, not of this module. There is no auth:
put it behind a reverse proxy that terminates TLS.

Messages the gateway itself sends (JSON text): ``{"status": "starting", ...}`` while the child comes
up, ``{"refused": "busy", "capacity": n, "retry_after_s": s}`` when full, and
``{"closing": "idle" | "time_limit" | "server_stopping" | "child_exited"}`` before it ends one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from fraktal.log import emit

TRY_AGAIN_LATER = 1013
LISTENING = "sim_serve_listening"


@dataclass(frozen=True)
class HostConfig:
    capacity: int = 10  # sessions at once
    idle_s: float = 30.0  # no message from the visitor for this long ends the session
    max_s: float = 900.0  # the most one session lasts
    start_timeout_s: float = 120.0  # the child must be listening by then
    retry_after_s: int = 30  # what a refused visitor is told
    max_message_bytes: int = 4096  # what a visitor may send


Argv = Callable[[int, Path], Sequence[str]]  # (a port to listen on, a run directory) -> command


@dataclass(eq=False)  # compared and hashed by identity: a set holds them
class _Live:
    started: float
    last_heard: float
    child: asyncio.subprocess.Process | None = None
    run_dir: Path | None = None


@dataclass
class Host:
    config: HostConfig
    argv: Argv  # how to start a child; it must print the ``sim_serve_listening`` line on stderr
    sessions: set[_Live] = field(default_factory=set)
    served: int = 0
    refused: int = 0
    reaped_idle: int = 0
    reaped_time: int = 0
    _stopping: bool = False

    async def handler(self, ws: ServerConnection) -> None:
        cfg = self.config
        if self._stopping or len(self.sessions) >= cfg.capacity:
            self.refused += 1
            await ws.send(json.dumps({"refused": "busy", "capacity": cfg.capacity,
                                      "retry_after_s": cfg.retry_after_s}))  # fmt: skip
            await ws.close(TRY_AGAIN_LATER, "busy: try again later")
            return
        now = time.monotonic()
        live = _Live(now, now)
        self.sessions.add(live)  # counted before the child exists: a rush cannot overshoot the cap
        self.served += 1
        reason = "visitor_left"
        try:
            await ws.send(json.dumps({"status": "starting", "capacity": cfg.capacity}))
            port = await self._start(live)
            async with connect(f"ws://127.0.0.1:{port}", max_size=None) as upstream:
                reason = await self._relay(ws, upstream, live)
        except (OSError, TimeoutError, RuntimeError, ConnectionClosed) as err:
            reason = "child_exited"
            emit("sim_host_session_error", error=str(err) or type(err).__name__)
        finally:
            with contextlib.suppress(ConnectionClosed):
                if reason != "visitor_left":
                    await ws.send(json.dumps({"closing": reason}))
                await ws.close()
            await self._stop(live)
            self.sessions.discard(live)
            seconds = round(time.monotonic() - live.started, 1)
            emit("sim_host_session_end", reason=reason, seconds=seconds, active=len(self.sessions))

    async def _start(self, live: _Live) -> int:
        live.run_dir = Path(tempfile.mkdtemp(prefix="fraktal-host-"))
        port = _free_port()
        live.child = await asyncio.create_subprocess_exec(
            *self.argv(port, live.run_dir / "run"),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )  # fmt: skip
        assert live.child.stderr is not None
        stderr = live.child.stderr

        async def until_listening() -> int:
            while line := await stderr.readline():
                if LISTENING in line.decode(errors="replace"):
                    return port
            raise RuntimeError("the simulation process exited before it listened")

        try:
            return await asyncio.wait_for(until_listening(), self.config.start_timeout_s)
        finally:
            asyncio.ensure_future(_drain(stderr))  # keep the child from blocking on a full pipe

    async def _relay(self, ws: ServerConnection, upstream: Any, live: _Live) -> str:
        cfg = self.config

        async def up() -> str:  # visitor -> child
            async for message in ws:
                live.last_heard = time.monotonic()
                if isinstance(message, bytes) or len(message) > cfg.max_message_bytes:
                    continue  # the child would refuse it too; do not even pass it on
                await upstream.send(message)
            return "visitor_left"

        async def down() -> str:  # child -> visitor
            async for message in upstream:
                await ws.send(message)
            return "child_exited"

        async def watch() -> str:  # the clock
            while True:
                await asyncio.sleep(min(1.0, cfg.idle_s / 4))
                now = time.monotonic()
                if now - live.last_heard > cfg.idle_s:
                    self.reaped_idle += 1
                    return "idle"
                if now - live.started > cfg.max_s:
                    self.reaped_time += 1
                    return "time_limit"
                if self._stopping:
                    return "server_stopping"

        tasks = [asyncio.ensure_future(t()) for t in (up, down, watch)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            return next(iter(done)).result()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _stop(self, live: _Live) -> None:
        child = live.child
        try:
            if child is not None and child.returncode is None:
                child.terminate()
                try:
                    await asyncio.wait_for(child.wait(), 10.0)
                except TimeoutError:
                    child.kill()
                    await child.wait()
        finally:  # even if this task is cancelled mid-way
            if live.run_dir is not None:
                shutil.rmtree(live.run_dir, ignore_errors=True)

    def status(self) -> dict[str, int]:
        return {"active": len(self.sessions), "capacity": self.config.capacity,
                "served": self.served, "refused": self.refused,
                "reaped_idle": self.reaped_idle, "reaped_time": self.reaped_time}  # fmt: skip


async def _drain(stream: asyncio.StreamReader) -> None:
    with contextlib.suppress(Exception):
        while await stream.read(65536):
            pass


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sim_serve_argv(world: Path, extra: Sequence[str]) -> Argv:
    """The default child: ``fraktal sim-serve WORLD`` on the given port, with ``extra`` options."""

    def argv(port: int, run_dir: Path) -> list[str]:
        return [sys.executable, "-m", "fraktal", "sim-serve", str(world), "--out", str(run_dir),
                "--port", str(port), *extra]  # fmt: skip

    return argv


async def serve_host(
    host: Host,
    address: str = "127.0.0.1",
    port: int = 8765,
    *,
    stop: asyncio.Event | None = None,
    on_ready: Callable[[int], None] | None = None,
) -> dict[str, int]:
    """Serve until ``stop`` is set (or SIGINT/SIGTERM); ends every session, returns the counts."""
    stop = stop or asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    async with serve(host.handler, address, port, max_size=host.config.max_message_bytes) as server:
        bound = int(server.sockets[0].getsockname()[1])
        emit("sim_host_listening", host=address, port=bound, capacity=host.config.capacity)
        if on_ready:
            on_ready(bound)
        await stop.wait()
        host._stopping = True
        while host.sessions:  # each relay sees _stopping within a second and closes politely
            await asyncio.sleep(0.1)
    return host.status()


__all__ = ["Host", "HostConfig", "serve_host", "sim_serve_argv"]
