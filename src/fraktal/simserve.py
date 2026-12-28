"""A live simulation session over WebSocket (ADR-0016): the world steps at real time, viewers watch.

One session per process. Every tick the server steps the world; every ``snapshot_every`` ticks it
sends all clients one binary frame (below). A client can send a command as a JSON text message;
the server stamps it for the tick ``COMMAND_LEAD_TICKS`` ahead, logs it (``commands.jsonl``) and
answers with an ack naming that tick. The session writes an ordinary run directory, so a live
session replays to the same ``sim_sha256`` with ``fraktal sim-replay`` (ADR-0017).

Wall-clock time only paces the loop; the world's state depends on ticks and the logged commands.

Snapshot frame, little-endian: ``"FSN1"``, tick (u32), cars (u32), people (u32), then for cars and
then for people four float32 arrays of that length: x, y, heading, speed. Agent ``k`` is
``car-{k:04d}`` or ``person-{k:04d}``; metres in tile coordinates, radians anticlockwise from east.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
import struct
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.asyncio.server import broadcast as _broadcast

from fraktal.agents import SIM_DT
from fraktal.log import emit
from fraktal.simrun import AVATAR, Command, RunError, RunWriter, parse_command

MAGIC = b"FSN1"
HEADER = struct.Struct("<4sIII")
FIELDS = ("x", "y", "heading", "speed")
COMMAND_LEAD_TICKS = 2
MAX_MESSAGE_BYTES = 4096


def encode_snapshot(world: Any) -> bytes:
    cars, people = world.snapshot(), world.people_snapshot()
    parts = [HEADER.pack(MAGIC, world.tick, len(cars["x"]), len(people["x"]))]
    for group in (cars, people):
        parts += [np.asarray(group[k], dtype="<f4").tobytes() for k in FIELDS]
    return b"".join(parts)


def decode_snapshot(data: bytes) -> dict[str, Any]:
    """The inverse of ``encode_snapshot``: tick and, per kind, a dict of the four arrays."""
    magic, tick, n_cars, n_people = HEADER.unpack_from(data)
    if magic != MAGIC or len(data) != HEADER.size + 16 * (n_cars + n_people):
        raise ValueError("not a snapshot frame")
    at, out = HEADER.size, {"tick": tick}
    for kind, n in (("cars", n_cars), ("people", n_people)):
        group = {}
        for k in FIELDS:
            group[k] = np.frombuffer(data, dtype="<f4", count=n, offset=at)
            at += 4 * n
        out[kind] = group
    return out


class Session:
    def __init__(
        self,
        writer: RunWriter,
        *,
        tick_s: float = SIM_DT,
        snapshot_every: int = 1,
        max_ticks: int | None = None,
        wait_for_client: bool = True,
        mind: Any = None,
    ) -> None:
        if tick_s < 0 or snapshot_every < 1:
            raise ValueError("tick_s must not be negative and snapshot_every at least 1")
        self.writer, self.tick_s, self.snapshot_every = writer, tick_s, snapshot_every
        self.max_ticks, self.wait_for_client = max_ticks, wait_for_client
        self.mind = mind  # a ``fraktal.mind.Mind``: model agents decide for some walkers
        self.clients: set[ServerConnection] = set()
        self._first_client = asyncio.Event()
        self._avatar_owner: ServerConnection | None = None  # the client driving the player's car
        self._over = False

    @property
    def world(self) -> Any:
        return self.writer.world

    def hello(self) -> str:
        w = self.world
        return json.dumps({"hello": {
            "format": "fraktal-sim-1", "dt": SIM_DT, "tick": w.tick, "cars": len(w.ids),
            "people": len(w.people_ids), "snapshot_magic": MAGIC.decode(),
            "fields": list(FIELDS), "command_lead_ticks": COMMAND_LEAD_TICKS,
        }})  # fmt: skip

    def command(
        self, message: str | bytes, sender: ServerConnection | None = None
    ) -> dict[str, Any]:
        """Handle one client message; the reply is the ack or an error, never an exception."""
        try:
            if isinstance(message, bytes) or len(message) > MAX_MESSAGE_BYTES:
                raise RunError("send a short JSON text message")
            raw = json.loads(message)
            if not isinstance(raw, dict):
                raise RunError("send a JSON object")
            if raw.get("kind") == "ping":  # a viewer that sends nothing else says it is still there
                return {"pong": self.world.tick}
            if str(raw.get("kind", "")).startswith("avatar"):
                raw.setdefault("car", AVATAR)
            raw["tick"] = self.world.tick + COMMAND_LEAD_TICKS
            command = parse_command(raw, set(self.world.ids), "message", set(self.world.group_ids))
            if command.kind.startswith("avatar") and self._avatar_owner not in (None, sender):
                raise RunError("the avatar is being driven by another client")
            self.writer.schedule(command)
        except (ValueError, KeyError, TypeError) as err:  # RunError is a ValueError
            return {"error": str(err) or type(err).__name__}
        if command.kind.startswith("avatar"):
            self._avatar_owner = sender if command.kind == "avatar" else None
        return {"ack": command.as_dict()}

    async def handler(self, ws: ServerConnection) -> None:
        await ws.send(self.hello())
        self.clients.add(ws)
        self._first_client.set()
        try:
            async for message in ws:
                await ws.send(json.dumps(self.command(message, ws)))
        finally:
            self.clients.discard(ws)
            if self._avatar_owner is ws and not self._over:  # the player left: the car goes
                self._avatar_owner = None
                off = Command(self.world.tick + COMMAND_LEAD_TICKS, "avatar_off", AVATAR)
                with contextlib.suppress(RunError):
                    self.writer.schedule(off)

    async def run(self, stop: asyncio.Event) -> None:
        """Step until ``max_ticks`` or ``stop``; wall-clock time only decides when."""
        if self.wait_for_client:
            waiting = asyncio.ensure_future(self._first_client.wait())
            halt = asyncio.ensure_future(stop.wait())
            await asyncio.wait({waiting, halt}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
            halt.cancel()
        due = time.monotonic()
        while not stop.is_set() and (self.max_ticks is None or self.world.tick < self.max_ticks):
            if self.mind is not None:
                # a model may be slow (a server call): off the loop, and the world is not touched
                # meanwhile because nothing else steps it
                for decision in await asyncio.to_thread(self.mind.issue, self.world):
                    self.writer.schedule_decision(decision)
            self.writer.step()
            if self.world.tick % self.snapshot_every == 0 and self.clients:
                _broadcast(self.clients, encode_snapshot(self.world))
            due += self.tick_s
            behind = time.monotonic() - due
            if behind > 0:  # a paced session does not race to catch up
                due += behind
            await asyncio.sleep(max(-behind, 0.0))
        self._over = True


async def serve_session(
    session: Session,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    stop: asyncio.Event | None = None,
    on_ready: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Serve ``session`` until it ends (or ``stop`` is set, or Ctrl-C); returns run.json."""
    stop = stop or asyncio.Event()
    loop = asyncio.get_running_loop()
    with contextlib.suppress(NotImplementedError, RuntimeError):  # not on every platform or thread
        loop.add_signal_handler(signal.SIGINT, stop.set)
    try:
        async with serve(session.handler, host, port, max_size=MAX_MESSAGE_BYTES) as server:
            bound = int(server.sockets[0].getsockname()[1])
            emit("sim_serve_listening", host=host, port=bound)
            if on_ready:
                on_ready(bound)
            await session.run(stop)
    finally:
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.remove_signal_handler(signal.SIGINT)
    return session.writer.finish()


__all__ = ["COMMAND_LEAD_TICKS", "Session", "decode_snapshot", "encode_snapshot", "serve_session"]
