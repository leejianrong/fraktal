"""A simulation run on disk: inputs, command log, states, checkpoints, and replay (ADR-0017).

A run directory holds::

    run.json          what was run (seed, config, tile, graph and command hashes) and its sim_sha256
    commands.jsonl    the live inputs, one JSON object a line, stamped with the tick they act on
    states.parquet    every car's position, heading and speed every ``keep_every`` ticks
    checkpoints/      ``ckpt_<tick>.npz``, the state to resume from

``replay`` rebuilds the world from ``run.json`` and the command log, makes no other input, and must
reach the recorded ``sim_sha256``. A log that was edited, cut short or does not fit the world fails
loudly rather than replaying something else.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from fraktal.agents import SIM_DT, Graph, Tracks, TrafficConfig
from fraktal.kernels.detmath import atan2, hypot
from fraktal.log import emit
from fraktal.markings import Zebra
from fraktal.mind import Decision, apply_action
from fraktal.sim import PEOPLE_STATE, SimConfig, World

COMMAND_KINDS = ("speed_factor", "avatar", "avatar_off", "group_goal", "road_close", "road_open")
FIELDS = ("x", "y", "heading", "speed")
AVATAR = "player"  # the one avatar a session has: a car driven from outside
FORMAT = "fraktal-run-1"
CHECKPOINT_ARRAYS = ("s", "v", "waited", "factor", *PEOPLE_STATE, "avatar", "barriers")


class RunError(ValueError):
    """A run directory or command log that cannot be trusted."""


@dataclass(frozen=True)
class Command:
    """A live input. ``speed_factor`` slows or holds one car (``value``); ``avatar`` puts the
    player's car at ``pose`` (x, y, heading, speed); ``avatar_off`` takes it away; ``group_goal``
    sends a group (named in ``car``) to ``pose[:2]``; ``road_close`` and ``road_open`` shut and
    reopen the road nearest ``pose[:2]``."""

    tick: int  # acts on the step from this tick to the next
    kind: str
    car: str  # what it is for: a car, ``AVATAR`` or a group
    value: float = 0.0
    pose: tuple[float, float, float, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {"tick": self.tick, "kind": self.kind, "car": self.car}
        if self.kind == "speed_factor":
            return {**base, "value": self.value}
        if self.kind == "avatar" and self.pose is not None:
            return {**base, **dict(zip(("x", "y", "heading", "speed"), self.pose, strict=True))}
        if self.kind in ("road_close", "road_open") and self.pose is not None:
            return {"tick": self.tick, "kind": self.kind, "x": self.pose[0], "y": self.pose[1]}
        if self.kind == "group_goal" and self.pose is not None:
            return {"tick": self.tick, "kind": self.kind, "group": self.car,
                    "x": self.pose[0], "y": self.pose[1]}  # fmt: skip
        return base


def graph_sha256(graph: Graph) -> str:
    """Hash of the road graph a run was made on, so a replay on other roads is refused."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(graph.nodes, dtype="float64").tobytes())
    for e in graph.edges:
        h.update(f"{e.u}|{e.v}|{e.road_class}|{e.width_m}".encode())
        h.update(np.ascontiguousarray(e.coords, dtype="float64").tobytes())
    return h.hexdigest()


def crossings_sha256(crossings: Sequence[Zebra]) -> str:
    """Hash of the crossings people may use, so a replay with other zebras is refused."""
    return hashlib.sha256(repr([dataclasses.astuple(z) for z in crossings]).encode()).hexdigest()


def parse_command(
    raw: Any, ids: set[str], where: str, groups: frozenset[str] | set[str] = frozenset()
) -> Command:
    """One command from its JSON object, checked for kind, target and values."""
    try:
        tick, kind = int(raw["tick"]), str(raw["kind"])
        if kind not in COMMAND_KINDS:
            raise RunError(f"{where}: unknown kind {kind!r}")
        if kind in ("road_close", "road_open"):
            spot = (float(raw["x"]), float(raw["y"]))
            if not all(math.isfinite(v) for v in spot):
                raise RunError(f"{where}: a closure point must be finite")
            return Command(tick, kind, "road", pose=(spot[0], spot[1], 0.0, 0.0))
        if kind == "group_goal":
            group = str(raw["group"])
            if group not in groups:
                raise RunError(f"{where}: no such group {group!r}")
            goal = (float(raw["x"]), float(raw["y"]))
            if not all(math.isfinite(v) for v in goal):
                raise RunError(f"{where}: a goal must be finite")
            return Command(tick, kind, group, pose=(goal[0], goal[1], 0.0, 0.0))
        car = str(raw["car"])
        if kind == "speed_factor":
            if car not in ids:
                raise RunError(f"{where}: no such car {car!r}")
            value = float(raw["value"])
            if not 0.0 <= value <= 1.5:
                raise RunError(f"{where}: speed factor {value} is outside 0 to 1.5")
            return Command(tick, kind, car, value)
        if car != AVATAR:
            raise RunError(f"{where}: the avatar is called {AVATAR!r}, not {car!r}")
        if kind == "avatar_off":
            return Command(tick, kind, car)
        pose = (float(raw["x"]), float(raw["y"]), float(raw["heading"]), float(raw["speed"]))
        if not (all(math.isfinite(v) for v in pose) and 0.0 <= pose[3] < 100.0):
            raise RunError(f"{where}: avatar pose must be finite, speed from 0 to 100 m/s")
        return Command(tick, kind, car, pose=pose)
    except (ValueError, KeyError, TypeError) as err:
        if isinstance(err, RunError):
            raise
        raise RunError(f"{where}: not a command ({err})") from err


def parse_commands(
    text: str, ids: list[str], ticks: int, source: str = "commands", groups: Sequence[str] = ()
) -> list[Command]:
    """The commands in a JSONL log, checked: valid JSON, known kind and car, in range, in order."""
    known = set(ids)
    out: list[Command] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{source}:{number}"
        try:
            raw = json.loads(line)
        except ValueError as err:
            raise RunError(f"{where}: not a command ({err})") from err
        command = parse_command(raw, known, where, set(groups))
        if not 0 <= command.tick < ticks:
            raise RunError(f"{where}: tick {command.tick} is outside the run (0 to {ticks - 1})")
        if out and command.tick < out[-1].tick:
            raise RunError(f"{where}: tick {command.tick} comes after tick {out[-1].tick}")
        out.append(command)
    return out


def avatar_path(
    points: Sequence[tuple[float, float]], speed_mps: float, start_tick: int, last_tick: int
) -> list[Command]:
    """A scripted avatar: ``avatar`` commands that drive a polyline at a steady speed, one a tick.

    These are the commands a human avatar's client sends, so scripted and human avatars share the
    code path from ``Command`` to ``World.set_avatar``; at the end of the path the avatar is taken
    away. ``last_tick`` is the last tick it may act on.
    """
    if len(points) < 2 or not 0.0 < speed_mps < 100.0:
        raise RunError("a scripted avatar needs two points and a speed from 0 to 100 m/s")
    pts = np.asarray(points, dtype="float64")
    legs = hypot(*np.diff(pts, axis=0).T)
    if not (legs > 0.0).all():
        raise RunError("a scripted avatar's points must all differ from the one before")
    at = np.concatenate([[0.0], np.cumsum(legs)])
    out: list[Command] = []
    for tick in range(start_tick, last_tick + 1):
        d = (tick - start_tick) * SIM_DT * speed_mps
        if d >= at[-1]:
            out.append(Command(tick, "avatar_off", AVATAR))
            break
        k = int(np.searchsorted(at, d, side="right")) - 1
        w = (d - at[k]) / legs[k]
        p = pts[k] + (pts[k + 1] - pts[k]) * w
        heading = float(atan2(*(pts[k + 1] - pts[k])[::-1]))
        out.append(
            Command(tick, "avatar", AVATAR, pose=(float(p[0]), float(p[1]), heading, speed_mps))
        )
    return out


def parse_decisions(
    text: str, world: World, ticks: int, source: str = "decisions"
) -> list[Decision]:
    """The decisions in a JSONL log, checked: valid, for a walker who can be asked, in the run."""
    out: list[Decision] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{source}:{number}"
        try:
            d = Decision.from_dict(json.loads(line))
        except ValueError as err:
            raise RunError(f"{where}: {err}") from err
        if d.agent not in world.people_ids:
            raise RunError(f"{where}: no such person {d.agent!r}")
        if not 0 <= d.tick < d.apply_tick < ticks:
            raise RunError(
                f"{where}: acts at tick {d.apply_tick}, outside the run (to {ticks - 1})"
            )
        if out and d.apply_tick < out[-1].apply_tick:
            raise RunError(f"{where}: tick {d.apply_tick} comes after tick {out[-1].apply_tick}")
        out.append(d)
    return out


def _apply(world: World, by_tick: Mapping[int, Sequence[Command | Decision]]) -> None:
    """Do what is stamped for this tick: the commands, then the model agents' decisions."""
    now = by_tick.get(world.tick, ())
    for item in now:
        if isinstance(item, Command):
            _command(world, item)
    for item in now:
        if isinstance(item, Decision):
            try:
                apply_action(world, item.agent, item.action)
            except ValueError as err:
                raise RunError(f"tick {item.apply_tick}: {item.agent}: {err}") from err


def _command(world: World, c: Command) -> None:
    try:
        if c.kind == "speed_factor":
            world.speed_factor(c.car, c.value)
        elif c.kind == "avatar" and c.pose is not None:
            world.set_avatar(*c.pose)
        elif c.kind == "group_goal" and c.pose is not None:
            world.group_goal(c.car, c.pose[0], c.pose[1])
        elif c.kind == "road_close" and c.pose is not None:
            world.close_road(c.pose[0], c.pose[1])
        elif c.kind == "road_open" and c.pose is not None:
            world.open_road(c.pose[0], c.pose[1])
        else:
            world.clear_avatar()
    except ValueError as err:
        raise RunError(f"tick {c.tick}: {err}") from err


def _config_from(d: dict[str, Any]) -> SimConfig:
    # JSON gives a list back
    walk = {"stop_s": tuple(d["stop_s"]), "group_size": tuple(d.get("group_size", (2, 5)))}
    return SimConfig(**{**d, **walk, "traffic": TrafficConfig(**d["traffic"])})


def _checkpoint_path(out: Path, tick: int) -> Path:
    return out / "checkpoints" / f"ckpt_{tick:07d}.npz"


def _save_checkpoint(out: Path, world: World) -> None:
    ck = world.checkpoint()
    path = _checkpoint_path(out, world.tick)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: ck[k] for k in CHECKPOINT_ARRAYS}
    np.savez(path, tick=ck["tick"], chain=np.frombuffer(ck["chain"], dtype="uint8"), **arrays)


def load_checkpoint(out: Path, tick: int) -> dict[str, Any]:
    path = _checkpoint_path(out, tick)
    if not path.exists():
        raise RunError(f"no checkpoint at tick {tick} in {out}")
    with np.load(path, allow_pickle=False) as z:
        names = CHECKPOINT_ARRAYS
        return {"tick": int(z["tick"]), "chain": z["chain"].tobytes(), **{k: z[k] for k in names}}


class RunWriter:
    """Writes a run directory as the world steps. Offline runs and live sessions both use it.

    ``schedule`` appends a command to ``commands.jsonl`` (flushed at once, so a crash loses nothing
    that was acknowledged); ``step`` applies the commands for each tick, steps the world and writes
    states and checkpoints; ``finish`` writes ``run.json``. A run that is never finished has no
    ``run.json`` and cannot be replayed, but its checkpoints are there.
    """

    def __init__(
        self,
        graph: Graph,
        seed: int,
        config: SimConfig,
        out: Path,
        crossings: Sequence[Zebra] = (),
        *,
        checkpoint_every: int = 600,
        keep_every: int = 10,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if checkpoint_every < 1 or keep_every < 1:
            raise RunError("checkpoint_every and keep_every must be at least 1")
        self.world = World(graph, seed, config, crossings)
        self.out, self.seed, self.config = out, seed, config
        self.checkpoint_every, self.keep_every, self.meta = checkpoint_every, keep_every, meta or {}
        self._graph_sha, self._crossings_sha = graph_sha256(graph), crossings_sha256(crossings)
        self._pending: dict[int, list[Command | Decision]] = defaultdict(list)
        self._last_command_tick = 0
        out.mkdir(parents=True, exist_ok=True)
        self._log = (out / "commands.jsonl").open("w")
        self._decisions = (out / "decisions.jsonl").open("w")
        self._last_decision_tick = 0
        schema = pa.schema(
            [("tick", pa.int32()), ("kind", pa.string()), ("agent", pa.string())]
            + [(name, pa.float64()) for name in ("x", "y", "heading", "speed")]
        )
        self._schema = schema
        self._states = pq.ParquetWriter(out / "states.parquet", schema)
        self._kinds = [
            ("car", self.world.ids, self.world.snapshot),
            ("person", self.world.people_ids, self.world.people_snapshot),
        ]
        self._write_states()

    def schedule(self, command: Command) -> None:
        """Log a command and queue it for its tick (not in the past, not before an earlier one)."""
        if command.tick < self.world.tick:
            raise RunError(f"tick {command.tick} has passed (the run is at {self.world.tick})")
        if command.tick < self._last_command_tick:
            raise RunError(f"tick {command.tick} comes after tick {self._last_command_tick}")
        line = json.dumps(command.as_dict(), sort_keys=True)
        parse_commands(line, self.world.ids, command.tick + 1, groups=self.world.group_ids)
        self._log.write(line + "\n")
        self._log.flush()
        self._last_command_tick = command.tick
        self._pending[command.tick].append(command)

    def schedule_decision(self, decision: Decision) -> None:
        """Log a model agent's decision and queue its action for the tick it acts at."""
        if decision.apply_tick <= self.world.tick:
            raise RunError(
                f"tick {decision.apply_tick} has passed (the run is at {self.world.tick})"
            )
        if decision.apply_tick < self._last_decision_tick:
            raise RunError(
                f"tick {decision.apply_tick} comes after tick {self._last_decision_tick}"
            )
        line = json.dumps(decision.as_dict(), sort_keys=True)
        parse_decisions(line, self.world, decision.apply_tick + 1)
        self._decisions.write(line + "\n")
        self._decisions.flush()
        self._last_decision_tick = decision.apply_tick
        self._pending[decision.apply_tick].append(decision)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            _apply(self.world, self._pending)
            self._pending.pop(self.world.tick, None)
            self.world.step()
            if self.world.tick % self.keep_every == 0:
                self._write_states()
            if self.world.tick % self.checkpoint_every == 0:
                _save_checkpoint(self.out, self.world)
                emit("sim_run", tick=self.world.tick, sim_sha256=self.world.sim_sha256)

    def _write_states(self) -> None:
        w = self.world
        for kind, names, snapshot in self._kinds:
            if not names:
                continue
            p = snapshot()
            self._states.write_table(pa.table(
                [pa.array(np.full(len(names), w.tick, dtype="int32")),
                 pa.array([kind] * len(names)), pa.array(names),
                 p["x"], p["y"], p["heading"], p["speed"]], schema=self._schema))  # fmt: skip

    def close(self) -> None:
        self._states.close()
        self._log.close()
        self._decisions.close()

    def finish(self) -> dict[str, Any]:
        """Close the files and write ``run.json``; returns its contents."""
        self.close()
        w = self.world
        # a command acked in the last ticks never acted; the log keeps only what the run applied
        kept = [x for x in (self.out / "commands.jsonl").read_text().splitlines()
                if json.loads(x)["tick"] < w.tick]  # fmt: skip
        log = "".join(x + "\n" for x in kept)
        (self.out / "commands.jsonl").write_text(log)
        acted = [x for x in (self.out / "decisions.jsonl").read_text().splitlines()
                 if json.loads(x)["apply_tick"] < w.tick]  # fmt: skip
        decisions = "".join(x + "\n" for x in acted)
        (self.out / "decisions.jsonl").write_text(decisions)
        record = {
            "format": FORMAT,
            "seed": self.seed,
            "ticks": w.tick,
            "dt": SIM_DT,
            "cars": len(w.ids),
            "people": len(w.people_ids),
            "crossings_sha256": self._crossings_sha,
            "config": dataclasses.asdict(self.config),
            "keep_every": self.keep_every,
            "checkpoint_every": self.checkpoint_every,
            "graph_sha256": self._graph_sha,
            "commands_sha256": hashlib.sha256(log.encode()).hexdigest(),
            "decisions_sha256": hashlib.sha256(decisions.encode()).hexdigest(),
            "sim_sha256": w.sim_sha256,
            "meta": self.meta,
        }
        (self.out / "run.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return record


def run(
    graph: Graph,
    seed: int,
    config: SimConfig,
    ticks: int,
    out: Path,
    *,
    commands: list[Command] | None = None,
    crossings: Sequence[Zebra] = (),
    checkpoint_every: int = 600,
    keep_every: int = 10,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``ticks`` steps, writing the run directory ``out``; returns the contents of run.json."""
    if ticks < 0:
        raise RunError("ticks must not be negative")
    commands = sorted(commands or [], key=lambda c: c.tick)  # stable: same-tick order is kept
    # a round trip through the parser rejects bad commands before anything is written
    probe = World(graph, seed, config, crossings)
    lines = "\n".join(json.dumps(c.as_dict()) for c in commands)
    parse_commands(lines, probe.ids, ticks, groups=probe.group_ids)
    writer = RunWriter(
        graph, seed, config, out, crossings,
        checkpoint_every=checkpoint_every, keep_every=keep_every, meta=meta,
    )  # fmt: skip
    try:
        for c in commands:
            writer.schedule(c)
        writer.step(ticks)
        return writer.finish()
    finally:
        writer.close()


def load_run(out: Path) -> dict[str, Any]:
    path = out / "run.json"
    if not path.exists():
        raise RunError(f"{path} is missing: not a finished run")
    try:
        record = json.loads(path.read_text())
    except ValueError as err:
        raise RunError(f"{path}: not JSON ({err})") from err
    if record.get("format") != FORMAT:
        raise RunError(f"{path}: format {record.get('format')!r}, expected {FORMAT!r}")
    return record  # type: ignore[no-any-return]


def _rebuild(
    graph: Graph, out: Path, crossings: Sequence[Zebra]
) -> tuple[dict[str, Any], World, dict[int, list[Command | Decision]]]:
    """A run's record, a fresh world at tick 0 and its commands and decisions by tick, checked."""
    record = load_run(out)
    if graph_sha256(graph) != record["graph_sha256"]:
        raise RunError("the road graph differs from the one the run was made on")
    log_path = out / "commands.jsonl"
    if not log_path.exists():
        raise RunError(f"{log_path} is missing")
    log = log_path.read_text()
    if hashlib.sha256(log.encode()).hexdigest() != record["commands_sha256"]:
        raise RunError("commands.jsonl was changed after the run")
    if crossings_sha256(crossings) != record["crossings_sha256"]:
        raise RunError("the painted crossings differ from the ones the run was made with")
    world = World(graph, int(record["seed"]), _config_from(record["config"]), crossings)
    if len(world.ids) != record["cars"]:
        raise RunError(f"the world has {len(world.ids)} cars, the run had {record['cars']}")
    by_tick: dict[int, list[Command | Decision]] = defaultdict(list)
    for c in parse_commands(log, world.ids, int(record["ticks"]), str(log_path), world.group_ids):
        by_tick[c.tick].append(c)
    decisions_path = out / "decisions.jsonl"
    if "decisions_sha256" in record:  # runs made before models have no such file
        if not decisions_path.exists():
            raise RunError(f"{decisions_path} is missing")
        text = decisions_path.read_text()
        if hashlib.sha256(text.encode()).hexdigest() != record["decisions_sha256"]:
            raise RunError("decisions.jsonl was changed after the run")
        for d in parse_decisions(text, world, int(record["ticks"]), str(decisions_path)):
            by_tick[d.apply_tick].append(d)
    return record, world, by_tick


def _check_hash(world: World, record: dict[str, Any]) -> None:
    if world.sim_sha256 != record["sim_sha256"]:
        raise RunError(f"replay diverged: {world.sim_sha256} is not {record['sim_sha256']}")


def replay(
    graph: Graph, out: Path, from_tick: int | None = None, crossings: Sequence[Zebra] = ()
) -> dict[str, Any]:
    """Rerun a run from its inputs alone and check it reaches the recorded ``sim_sha256``.

    With ``from_tick`` the replay starts at that checkpoint instead of tick 0.
    """
    record, world, by_tick = _rebuild(graph, out, crossings)
    ticks = int(record["ticks"])
    if from_tick is not None:
        world.restore(load_checkpoint(out, from_tick))
    while world.tick < ticks:
        _apply(world, by_tick)
        world.step()
    _check_hash(world, record)
    return {
        "ok": True,
        "ticks": ticks,
        "cars": len(world.ids),
        "people": len(world.people_ids),
        "sim_sha256": world.sim_sha256,
    }


def _blend(
    a: dict[str, np.ndarray[Any, Any]], b: dict[str, np.ndarray[Any, Any]], w: float
) -> dict[str, np.ndarray[Any, Any]]:
    """The state a fraction ``w`` from ``a`` to ``b`` (heading by the short way round)."""
    turn = (b["heading"] - a["heading"] + np.pi) % (2.0 * np.pi) - np.pi
    return {
        "x": a["x"] + (b["x"] - a["x"]) * w,
        "y": a["y"] + (b["y"] - a["y"]) * w,
        "heading": a["heading"] + turn * w,
        "speed": a["speed"] + (b["speed"] - a["speed"]) * w,
    }


def bake(
    graph: Graph,
    out: Path,
    fps: float,
    crossings: Sequence[Zebra] = (),
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> tuple[Tracks, Tracks]:
    """The cars and the people of a run as renderer tracks, at ``fps`` frames a second.

    The run is stepped again from its inputs (so ``keep_every`` does not matter) and has to reach
    its recorded hash. A frame that falls on a tick is that tick's state; between ticks the state is
    blended linearly. Times start at 0 at ``start_s``. Nothing spawns or despawns yet, so there is
    no alive mask: every agent is in every frame.
    """
    if not (math.isfinite(fps) and 0.0 < fps <= 240.0):
        raise RunError("fps must be above 0 and at most 240")
    record, world, by_tick = _rebuild(graph, out, crossings)
    ticks = int(record["ticks"])
    length = ticks * SIM_DT
    if not 0.0 <= start_s < length:
        raise RunError(f"start_s {start_s} is outside the run (0 to {length:g} s)")
    span = length - start_s if duration_s is None else min(duration_s, length - start_s)
    frames = int(span * fps + 1e-9) + 1
    if frames < 2:
        raise RunError("the window holds fewer than two frames: raise fps or the duration")
    at = (start_s + np.arange(frames) / fps) / SIM_DT  # each frame, in ticks
    kinds = (
        ("cars", world.snapshot, world.ids),
        ("people", world.people_snapshot, world.people_ids),
    )
    grids = {k: {f: np.zeros((len(ids), frames)) for f in FIELDS} for k, _, ids in kinds}
    last = world.snapshot(), world.people_snapshot()
    nxt = 0
    while True:  # tick `world.tick` is now; frames up to it are filled from it and the one before
        now = world.snapshot(), world.people_snapshot()
        while nxt < frames and at[nxt] <= world.tick + 1e-9:
            w = 1.0 if world.tick == 0 else float(at[nxt] - (world.tick - 1))
            for (kind, _, _), before, after in zip(kinds, last, now, strict=True):
                for f, column in _blend(before, after, w).items():
                    grids[kind][f][:, nxt] = column
            nxt += 1
        if world.tick >= ticks or nxt >= frames:
            break
        last = now
        _apply(world, by_tick)
        world.step()
    if world.tick < ticks:  # stopped early: finish so the hash check below still means something
        while world.tick < ticks:
            _apply(world, by_tick)
            world.step()
    _check_hash(world, record)
    times = np.arange(frames) / fps
    made = []
    for kind, _, ids in kinds:
        g = grids[kind]
        attrs = world.people_attributes() if kind == "people" and world.group_ids else None
        made.append(Tracks(list(ids), times, g["x"], g["y"], g["heading"], g["speed"],
                           kind="car" if kind == "cars" else "person", attrs=attrs))  # fmt: skip
    return made[0], made[1]


__all__ = [
    "Command", "RunError", "avatar_path", "bake", "graph_sha256", "load_checkpoint", "load_run",
    "parse_commands", "parse_decisions", "replay", "run",
]  # fmt: skip
