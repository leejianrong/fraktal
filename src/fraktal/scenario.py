"""Scenario files: what to simulate, what happens when, and what to measure (FRK-200, ADR-0016).

A scenario is a small YAML file read into the frozen dataclasses below, rejected with the name of
the key that is wrong. Its events become tick-stamped commands, so a scenario run is an ordinary
run directory (`commands.jsonl`, `states.parquet`, ``run.json``) that replays to the same hash,
plus a ``metrics.json``. ``run.json`` records the scenario's hash in ``meta``.

```yaml
scenario: road_closure_v1
duration_s: 120
seed: 3
world: {size_m: 500}            # also: center: [lon, lat]; default the world's centre
traffic: {cars_per_km: 40}
people: {per_km: 30, group_share: 0.3, group_size: [2, 5]}
events:
  - {at_s: 20, kind: road_closure, for_s: 60}   # the road nearest (x, y), default the tile centre
metrics: [mean_speed, stopped_car_seconds, max_stopped_cars]
mind: {heroes: 3, budget: {calls_per_s: 2, total_calls: 60}}   # model agents: see ``fraktal.mind``
```
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from fraktal import mind as mind_mod
from fraktal import simrun, walknet
from fraktal.agents import SIM_DT, AgentError, Graph, TrafficConfig
from fraktal.markings import Zebra
from fraktal.semula_model import SemulaModel
from fraktal.sim import SimConfig, World

EVENT_KINDS = ("road_closure", "speed_factor", "group_goal", "scripted_avatar")
METRICS = (
    "mean_speed",  # metres a second, over every car and tick
    "stopped_car_seconds",  # car-seconds spent below 0.5 m/s: the delay
    "max_stopped_cars",  # the most cars stopped at once: the queue
    "crossings_completed",  # times a person stepped off a zebra
    "groups_arrived",  # group leaders standing at their goal at the end
    "model_calls",  # decisions asked of the model (never above the budget)
    "model_fallbacks",  # answers that were refused and replaced by "continue"
)
STOPPED_MPS = 0.5
_TOP = ("scenario", "description", "duration_s", "seed", "world", "traffic", "people", "events",
        "mind", "metrics")  # fmt: skip
_EVENT = ("at_s", "kind", "x", "y", "for_s", "car", "group", "value", "points", "speed_mps")


class ScenarioError(ValueError):
    """A scenario file that cannot be run; the message names the key."""


@dataclass(frozen=True)
class Event:
    at_s: float
    kind: str
    x: float | None = None  # where, in tile metres; None is the tile's centre (closure, goal)
    y: float | None = None
    for_s: float | None = None  # road_closure: reopen after this long (None: stays closed)
    car: str | None = None  # speed_factor
    group: str | None = None  # group_goal
    value: float | None = None  # speed_factor: 0 to 1.5
    points: tuple[tuple[float, float], ...] = ()  # scripted_avatar: the route
    speed_mps: float | None = None  # scripted_avatar


@dataclass(frozen=True)
class MindSpec:
    """Walkers whose next action a model chooses (see ``fraktal.mind``) and what it may spend."""

    agents: tuple[str, ...] = ()  # named walkers, or
    heroes: int = 0  # the first this many walkers who walk on their own
    period_s: float = 10.0
    latency_s: float = 0.5
    blocked_s: float = 5.0
    calls_per_s: float = 2.0
    total_calls: int = 100
    model: str = "scripted"  # "semula" (the server is SEMULA_URL) or "recorded" (a decisions file)
    recorded: str = (
        ""  # for "recorded": the decisions.jsonl of an earlier run, next to the scenario
    )
    project: str = "fraktal"  # the semula project the calls and recordings belong to
    batch: int = 25  # observations per semula request (its walkers are asked on the same tick)


@dataclass(frozen=True)
class Scenario:
    name: str
    duration_s: float = 60.0
    seed: int = 0
    size_m: float = 500.0
    center: tuple[float, float] | None = None
    cars_per_km: float = 6.0
    people_per_km: float = 0.0
    group_share: float = 0.0
    group_size: tuple[int, int] = (2, 5)
    events: tuple[Event, ...] = ()
    mind: MindSpec | None = None
    metrics: tuple[str, ...] = METRICS
    description: str = ""

    @property
    def ticks(self) -> int:
        return round(self.duration_s / SIM_DT)

    @property
    def sha256(self) -> str:
        """Hash of the validated scenario (not of the file's spelling), for ``run.json``."""
        text = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()

    def config(self, drive_side: str = "right") -> SimConfig:
        return SimConfig(
            traffic=TrafficConfig(cars_per_km=self.cars_per_km, drive_side=drive_side),
            duration_s=self.duration_s, people_per_km=self.people_per_km,
            group_share=self.group_share, group_size=self.group_size,
        )  # fmt: skip

    def without_events(self) -> Scenario:
        """The same scenario with nothing happening: the baseline to compare an event against."""
        return replace(self, events=())


# ---- reading ---------------------------------------------------------------------------------


def _number(where: str, value: Any, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ScenarioError(f"{where}: must be a number, not {value!r}")
    if (low is not None and value < low) or (high is not None and value > high):
        span = f"{low if low is not None else '-inf'} to {high if high is not None else 'inf'}"
        raise ScenarioError(f"{where}: {value} is outside {span}")
    return float(value)


def _mapping(where: str, value: Any, allowed: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ScenarioError(f"{where}: must be a mapping")
    for key in value:
        if key not in allowed:
            hint = difflib.get_close_matches(str(key), allowed, n=1)
            more = f" (did you mean {hint[0]!r}?)" if hint else f" (allowed: {', '.join(allowed)})"
            raise ScenarioError(f"{where}.{key}: unknown key{more}")
    return value


def _event(i: int, raw: Any, duration_s: float) -> Event:
    where = f"events[{i}]"
    d = _mapping(where, raw, _EVENT)
    for key in ("at_s", "kind"):
        if key not in d:
            raise ScenarioError(f"{where}.{key}: missing")
    kind = d["kind"]
    if kind not in EVENT_KINDS:
        raise ScenarioError(f"{where}.kind: {kind!r} is not one of {', '.join(EVENT_KINDS)}")
    at = _number(f"{where}.at_s", d["at_s"], 0.0)
    if at >= duration_s:
        raise ScenarioError(f"{where}.at_s: {at:g} is not before the end ({duration_s:g} s)")
    need: dict[str, Sequence[str]] = {
        "road_closure": ("x", "y", "for_s"), "speed_factor": ("car", "value"),
        "group_goal": ("group", "x", "y"), "scripted_avatar": ("points", "speed_mps"),
    }  # fmt: skip
    optional = {"road_closure": ("x", "y", "for_s"), "group_goal": ("x", "y")}.get(kind, ())
    for key in d:
        if key not in ("at_s", "kind", *need[kind]):
            raise ScenarioError(f"{where}.{key}: not used by a {kind} event")
    for key in need[kind]:
        if key not in d and key not in optional:
            raise ScenarioError(f"{where}.{key}: missing (a {kind} event needs it)")
    if ("x" in d) != ("y" in d):
        raise ScenarioError(
            f"{where}.{'y' if 'x' in d else 'x'}: missing (give x and y, or neither)"
        )
    fields: dict[str, Any] = {}
    for key in ("x", "y"):
        if key in d:
            fields[key] = _number(f"{where}.{key}", d[key])
    if "for_s" in d:
        fields["for_s"] = _number(f"{where}.for_s", d["for_s"], SIM_DT)
    if "value" in d:
        fields["value"] = _number(f"{where}.value", d["value"], 0.0, 1.5)
    if "speed_mps" in d:
        fields["speed_mps"] = _number(f"{where}.speed_mps", d["speed_mps"], 0.1, 99.0)
    for key in ("car", "group"):
        if key in d:
            if not isinstance(d[key], str) or not d[key]:
                raise ScenarioError(f"{where}.{key}: must be a name such as {key}-0000")
            fields[key] = d[key]
    if "points" in d:
        pts = d["points"]
        if not isinstance(pts, list) or len(pts) < 2:
            raise ScenarioError(f"{where}.points: needs a list of at least two [x, y]")
        fields["points"] = tuple(
            (_number(f"{where}.points[{k}][0]", p[0]), _number(f"{where}.points[{k}][1]", p[1]))
            if isinstance(p, list) and len(p) == 2
            else _bad(f"{where}.points[{k}]", "must be [x, y]")
            for k, p in enumerate(pts)
        )
    return Event(at, kind, **fields)


def _bad(where: str, why: str) -> Any:
    raise ScenarioError(f"{where}: {why}")


def _mind(raw: Any) -> MindSpec:
    d = _mapping("mind", raw, ("agents", "heroes", "period_s", "latency_s", "blocked_s", "budget",
                               "model", "semula", "recorded"))  # fmt: skip
    if ("agents" in d) == ("heroes" in d):
        raise ScenarioError(
            "mind.agents: give agents (names) or heroes (a count), not both or neither"
        )
    kw: dict[str, Any] = {}
    if "agents" in d:
        names = d["agents"]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ScenarioError("mind.agents: must be a list of names such as person-0003")
        kw["agents"] = tuple(dict.fromkeys(names))
    if "heroes" in d:
        kw["heroes"] = int(_number("mind.heroes", d["heroes"], 1.0, 100.0))
    for key, low, high in (("period_s", SIM_DT, 3600.0), ("latency_s", SIM_DT, 60.0),
                           ("blocked_s", 0.0, 600.0)):  # fmt: skip
        if key in d:
            kw[key] = _number(f"mind.{key}", d[key], low, high)
    if "budget" in d:
        b = _mapping("mind.budget", d["budget"], ("calls_per_s", "total_calls"))
        if "calls_per_s" in b:
            kw["calls_per_s"] = _number("mind.budget.calls_per_s", b["calls_per_s"], 0.01, 100.0)
        if "total_calls" in b:
            kw["total_calls"] = int(_number("mind.budget.total_calls", b["total_calls"], 0.0, 1e6))
    if "model" in d:
        if d["model"] not in ("scripted", "semula", "recorded"):
            raise ScenarioError(
                f"mind.model: {d['model']!r} is not one of scripted, semula, recorded"
            )
        kw["model"] = d["model"]
    if "recorded" in d:
        if not isinstance(d["recorded"], str) or not d["recorded"].strip():
            raise ScenarioError("mind.recorded: must be a path to a decisions.jsonl")
        kw["recorded"] = d["recorded"]
    if kw.get("model") == "recorded" and "recorded" not in kw:
        raise ScenarioError("mind.recorded: model recorded needs the path of a decisions.jsonl")
    if "semula" in d:
        sm = _mapping("mind.semula", d["semula"], ("project", "batch"))
        if "project" in sm:
            if not isinstance(sm["project"], str) or not sm["project"].strip():
                raise ScenarioError("mind.semula.project: must be a name")
            kw["project"] = sm["project"]
        if "batch" in sm:
            kw["batch"] = int(_number("mind.semula.batch", sm["batch"], 1.0, 100.0))
    return MindSpec(**kw)


def parse(text: str, source: str = "scenario") -> Scenario:
    """A ``Scenario`` from YAML text, or a ``ScenarioError`` that names the key at fault."""
    try:
        import yaml
    except ImportError as err:  # pragma: no cover - the sim group carries it
        raise ScenarioError("reading scenarios needs PyYAML: uv sync --group sim") from err
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as err:
        raise ScenarioError(f"{source}: not valid YAML ({err})") from err
    try:
        return _parse(raw)
    except ScenarioError as err:
        raise ScenarioError(f"{source}: {err}") from None


def _parse(raw: Any) -> Scenario:
    d = _mapping("file", raw, _TOP)
    if not isinstance(d.get("scenario"), str) or not d["scenario"]:
        raise ScenarioError("scenario: missing (a name for the scenario)")
    duration = _number("duration_s", d.get("duration_s", 60.0), 1.0, 7200.0)
    kw: dict[str, Any] = {"name": d["scenario"], "duration_s": duration}
    if "description" in d:
        kw["description"] = str(d["description"])
    if "seed" in d:
        seed = _number("seed", d["seed"], 0.0)
        if seed != int(seed):
            raise ScenarioError(f"seed: {seed:g} must be a whole number")
        kw["seed"] = int(seed)
    if "world" in d:
        world = _mapping("world", d["world"], ("size_m", "center"))
        if "size_m" in world:
            kw["size_m"] = _number("world.size_m", world["size_m"], 50.0, 20000.0)
        if "center" in world:
            c = world["center"]
            if not (isinstance(c, list) and len(c) == 2):
                raise ScenarioError("world.center: must be [lon, lat]")
            kw["center"] = (
                _number("world.center[0]", c[0], -180.0, 180.0),
                _number("world.center[1]", c[1], -90.0, 90.0),
            )
    if "traffic" in d:
        traffic = _mapping("traffic", d["traffic"], ("cars_per_km",))
        if "cars_per_km" in traffic:
            kw["cars_per_km"] = _number("traffic.cars_per_km", traffic["cars_per_km"], 0.0, 500.0)
    if "people" in d:
        people = _mapping("people", d["people"], ("per_km", "group_share", "group_size"))
        if "per_km" in people:
            kw["people_per_km"] = _number("people.per_km", people["per_km"], 0.0, 2000.0)
        if "group_share" in people:
            kw["group_share"] = _number("people.group_share", people["group_share"], 0.0, 1.0)
        if "group_size" in people:
            size = people["group_size"]
            if not (isinstance(size, list) and len(size) == 2):
                raise ScenarioError("people.group_size: must be [low, high]")
            lo = _number("people.group_size[0]", size[0], 2.0, 50.0)
            hi = _number("people.group_size[1]", size[1], lo, 50.0)
            kw["group_size"] = (int(lo), int(hi))
    if "events" in d:
        if not isinstance(d["events"], list):
            raise ScenarioError("events: must be a list")
        kw["events"] = tuple(_event(i, e, duration) for i, e in enumerate(d["events"]))
    if "mind" in d:
        kw["mind"] = _mind(d["mind"])
    if "metrics" in d:
        names = d["metrics"]
        if not isinstance(names, list) or not names:
            raise ScenarioError("metrics: must be a list of names")
        for k, n in enumerate(names):
            if n not in METRICS:
                raise ScenarioError(f"metrics[{k}]: {n!r} is not one of {', '.join(METRICS)}")
        kw["metrics"] = tuple(dict.fromkeys(names))
    return Scenario(**kw)


def load(path: Path) -> Scenario:
    spec = parse(path.read_text(), str(path))
    if spec.mind is not None and spec.mind.recorded:  # relative to the scenario file
        recorded = (path.parent / spec.mind.recorded).resolve()
        spec = replace(spec, mind=replace(spec.mind, recorded=str(recorded)))
    return spec


# ---- running ---------------------------------------------------------------------------------


def commands(scenario: Scenario, world: Any) -> list[simrun.Command]:
    """The tick-stamped commands the scenario's events come to, checked against ``world``."""
    centre = scenario.size_m / 2.0
    out: list[simrun.Command] = []
    for i, e in enumerate(scenario.events):
        tick = round(e.at_s / SIM_DT)
        spot = (e.x, e.y) if e.x is not None and e.y is not None else None
        try:
            if e.kind == "road_closure":  # no point given: the road nearest the tile's centre
                spot = spot or world.road_point_near(centre, centre)
                world.check_closure_point(*spot)
            elif e.kind == "group_goal":  # no point: the corner nearest the centre it can reach
                if e.group not in world.group_ids:
                    have = f"{len(world.group_ids)} groups" if world.group_ids else "no groups"
                    raise ScenarioError(f"events[{i}].group: no such group {e.group!r} ({have})")
                spot = spot or world.corner_near(str(e.group), centre, centre)
                world.check_goal_point(str(e.group), *spot)
        except AgentError as err:
            raise ScenarioError(f"events[{i}].x: {err}") from None
        at = (spot[0], spot[1], 0.0, 0.0) if spot else (centre, centre, 0.0, 0.0)
        if e.kind == "road_closure":
            out.append(simrun.Command(tick, "road_close", "road", pose=at))
            if e.for_s is not None and tick + round(e.for_s / SIM_DT) < scenario.ticks:
                out.append(
                    simrun.Command(tick + round(e.for_s / SIM_DT), "road_open", "road", pose=at)
                )
        elif e.kind == "speed_factor":
            if e.car not in world.ids:
                raise ScenarioError(f"events[{i}].car: no such car {e.car!r}")
            out.append(simrun.Command(tick, "speed_factor", str(e.car), float(e.value or 0.0)))
        elif e.kind == "group_goal":
            out.append(simrun.Command(tick, "group_goal", str(e.group), pose=at))
        else:
            try:
                out += simrun.avatar_path(
                    e.points, float(e.speed_mps or 0.0), tick, scenario.ticks - 1
                )
            except simrun.RunError as err:
                raise ScenarioError(f"events[{i}].points: {err}") from None
    return sorted(out, key=lambda c: c.tick)


def build_mind(scenario: Scenario, world: Any) -> mind_mod.Mind | None:
    """The model agents of the scenario (if any), each checked to be a walker who can be asked."""
    spec = scenario.mind
    if spec is None:
        return None
    alone = [
        p for k, p in enumerate(world.people_ids) if world.p_lead[k] < 0 or world.p_lead[k] == k
    ]
    names = spec.agents or tuple(alone[: spec.heroes])
    for k, name in enumerate(names):
        if name not in world.people_ids:
            raise ScenarioError(f"mind.agents[{k}]: no such person {name!r}")
        if name not in alone:
            raise ScenarioError(f"mind.agents[{k}]: {name} follows a leader: ask the leader")
    if not names:
        raise ScenarioError("mind.heroes: the world has no walker who can be asked")
    cfg = mind_mod.MindConfig(
        names, spec.period_s, max(1, round(spec.latency_s / SIM_DT)), spec.blocked_s,
        spec.calls_per_s, spec.total_calls, stagger=spec.model == "scripted",
    )  # fmt: skip
    model: mind_mod.Model = mind_mod.ScriptedModel()
    if spec.model == "recorded":
        try:
            model = mind_mod.RecordedModel(Path(spec.recorded).read_text())
        except (OSError, ValueError) as err:
            raise ScenarioError(f"mind.recorded: {spec.recorded}: {err}") from err
    if spec.model == "semula":
        model = SemulaModel(
            os.environ.get("SEMULA_URL", "http://127.0.0.1:8080"), spec.project, batch=spec.batch
        )
    return mind_mod.Mind(cfg, model)


@dataclass
class _Meter:
    """Running totals over a run: what ``metrics.json`` reports."""

    speed_sum: float = 0.0
    car_ticks: int = 0
    stopped_ticks: int = 0
    max_stopped: int = 0
    crossings: int = 0
    _on_cross: Any = field(default=None, repr=False)
    mind: Any = field(default=None, repr=False)

    def before(self, world: Any) -> None:
        if world.net is not None:
            self._on_cross = world.net.arc_kind[world.p_arc] == walknet.CROSS

    def after(self, world: Any) -> None:
        stopped = int((world.v < STOPPED_MPS).sum())
        self.speed_sum += float(world.v.sum())
        self.car_ticks += len(world.v)
        self.stopped_ticks += stopped
        self.max_stopped = max(self.max_stopped, stopped)
        if world.net is not None:
            now = world.net.arc_kind[world.p_arc] == walknet.CROSS
            self.crossings += int((self._on_cross & ~now).sum())

    def report(self, world: Any, names: Sequence[str]) -> dict[str, float]:
        values = {
            "mean_speed": self.speed_sum / self.car_ticks if self.car_ticks else 0.0,
            "stopped_car_seconds": self.stopped_ticks * SIM_DT,
            "max_stopped_cars": float(self.max_stopped),
            "crossings_completed": float(self.crossings),
            "groups_arrived": float(sum(1 for g in world.group_leader if world.p_goal[g] == -2)),
            "model_calls": float(self.mind.calls if self.mind else 0),
            "model_fallbacks": float(self.mind.fallbacks if self.mind else 0),
        }
        return {n: round(values[n], 4) for n in names}


def run(
    scenario: Scenario,
    graph: Graph,
    config: SimConfig,
    out: Path,
    crossings: Sequence[Zebra] = (),
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``scenario`` on ``graph`` into the run directory ``out`` and write its ``metrics.json``.

    Returns ``{"run": <run.json>, "metrics": {...}}``.
    """
    probe = World(graph, scenario.seed, config, crossings)  # checked before any file is written
    planned = commands(scenario, probe)
    mind = build_mind(scenario, probe)
    writer = simrun.RunWriter(
        graph, scenario.seed, config, out, crossings,
        meta={**(meta or {}), "scenario": scenario.name, "scenario_sha256": scenario.sha256},
    )  # fmt: skip
    meter = _Meter(mind=mind)
    try:
        try:
            for c in planned:
                writer.schedule(c)
        except simrun.RunError as err:
            raise ScenarioError(str(err)) from err
        for _ in range(scenario.ticks):
            meter.before(writer.world)
            if mind is not None:
                for decision in mind.issue(writer.world):
                    writer.schedule_decision(decision)
            writer.step()
            meter.after(writer.world)
        record = writer.finish()
    finally:
        writer.close()
    metrics = meter.report(writer.world, scenario.metrics)
    report = {
        "scenario": scenario.name, "scenario_sha256": scenario.sha256, "ticks": record["ticks"],
        "sim_sha256": record["sim_sha256"], "metrics": metrics,
    }  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return {"run": record, "metrics": metrics}


__all__ = [
    "METRICS",
    "Event",
    "MindSpec",
    "Scenario",
    "ScenarioError",
    "build_mind",
    "commands",
    "load",
    "parse",
    "run",
]
