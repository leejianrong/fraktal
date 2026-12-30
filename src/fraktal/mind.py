"""Model agents: what a few walkers can see, what they may do, and who pays for each decision.

(FRK-201, ADR-0016 and ADR-0017.) Rules still steer every agent every tick. A *model agent* is a
walker (alone or a group's leader) whose next high-level action comes from a ``Model`` on a slow
clock instead of from chance: the model is shown a text observation and answers with one JSON action
from a closed set. The answer is checked, and an invalid or unavailable one is replaced by
``continue`` and logged. Every decision is one line of ``decisions.jsonl`` that carries the action
to apply and the tick to apply it at (``tick + latency``), so a run replays without any model.

Time here is sim time: the clock is the tick counter, never the wall clock, and the call budget is a
token bucket over ticks (``calls_per_s`` refill, a total ceiling), so a run does not depend on how
fast a model answers. Requests are served by priority (blocked at a kerb, then timers), and what the
budget cannot serve is dropped: that agent stays on its rules.

Actions (the others of the plan, ``follow``, ``cross_at``, ``turn_at_next``, ``join`` and ``leave``,
are refused as "not available yet"):

``{"action": "continue"}``, ``{"action": "wait", "seconds": 3}``,
``{"action": "go_to", "x": 120, "y": 80}``,
``{"action": "speed_pref", "pref": "slow|normal|fast"}``, ``{"action": "say", "text": "..."}`` and
``{"action": "note", "text": "..."}`` (the agent's memory, shown again in its next observation).
``say`` and ``note`` do not touch the physics.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np

from fraktal import walknet
from fraktal.agents import SIM_DT, AgentError
from fraktal.kernels.detmath import atan2, hypot
from fraktal.sim import MAX_WAIT_S, World

ACTIONS = ("continue", "wait", "go_to", "speed_pref", "say", "note")
LATER = ("follow", "cross_at", "turn_at_next", "join", "leave")
PREFS = {"slow": 0.7, "normal": 1.0, "fast": 1.3}
TEXT_MAX = 200
RAW_MAX = 2000
NEAR_M, NEAR_K, CLOSURE_M = 30.0, 8, 50.0  # who an observation lists
P_BLOCKED, P_TIMER = 1, 2  # priorities: lower is served first


class ActionError(ValueError):
    """A model answer that is not a valid action; the message says why."""


@dataclass(frozen=True)
class Action:
    kind: str = "continue"
    seconds: float = 0.0
    x: float = 0.0
    y: float = 0.0
    pref: str = ""
    text: str = ""

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"action": self.kind}
        if self.kind == "wait":
            d["seconds"] = self.seconds
        elif self.kind == "go_to":
            d |= {"x": self.x, "y": self.y}
        elif self.kind == "speed_pref":
            d["pref"] = self.pref
        elif self.kind in ("say", "note"):
            d["text"] = self.text
        return d


_KEYS = {
    "continue": (), "wait": ("seconds",), "go_to": ("x", "y"), "speed_pref": ("pref",),
    "say": ("text",), "note": ("text",),
}  # fmt: skip


def parse_action(text: str) -> Action:
    """A model's answer (a JSON object) as an ``Action``, or ``ActionError`` saying why not."""
    try:
        raw = json.loads(text)
    except ValueError as err:
        raise ActionError(f"not JSON ({err})") from None
    if not isinstance(raw, dict) or not isinstance(raw.get("action"), str):
        raise ActionError('answer with an object like {"action": "continue"}')
    kind = raw["action"]
    if kind in LATER:
        raise ActionError(f"{kind} is not available yet")
    if kind not in ACTIONS:
        raise ActionError(f"unknown action {kind!r}: one of {', '.join(ACTIONS)}")
    extra = sorted(set(raw) - {"action", *_KEYS[kind]})
    if extra:
        raise ActionError(
            f"{kind} takes {', '.join(_KEYS[kind]) or 'no parameters'}, not {extra[0]}"
        )
    for key in _KEYS[kind]:
        if key not in raw:
            raise ActionError(f"{kind} needs {key}")

    def number(key: str, low: float | None = None, high: float | None = None) -> float:
        v = raw[key]
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ActionError(f"{key} must be a number")
        if (low is not None and v < low) or (high is not None and v > high):
            raise ActionError(f"{key} {v:g} is outside {low} to {high}")
        return float(v)

    if kind == "wait":
        return Action(kind, seconds=number("seconds", SIM_DT, MAX_WAIT_S))
    if kind == "go_to":
        return Action(kind, x=number("x"), y=number("y"))
    if kind == "speed_pref":
        if raw["pref"] not in PREFS:
            raise ActionError(f"pref must be one of {', '.join(PREFS)}")
        return Action(kind, pref=raw["pref"])
    if kind in ("say", "note"):
        t = raw["text"]
        if not isinstance(t, str) or not t.strip() or len(t) > TEXT_MAX:
            raise ActionError(f"text must be 1 to {TEXT_MAX} characters")
        return Action(kind, text=t)
    return Action(kind)


@dataclass(frozen=True)
class Decision:
    """One model call and what came of it: a line of ``decisions.jsonl``."""

    tick: int  # when the observation was taken
    apply_tick: int  # when ``action`` acts: ``tick + latency``
    agent: str
    reason: str  # "timer" or "blocked"
    obs_sha256: str  # the observation that was shown
    raw: str  # the model's answer, as given (cut to ``RAW_MAX``)
    action: Action  # what is applied: the answer, or ``continue`` if it was refused
    fallback: str = ""  # why the answer was replaced, "" if it was not

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.as_dict()
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Decision:
        try:
            return Decision(
                int(d["tick"]), int(d["apply_tick"]), str(d["agent"]), str(d["reason"]),
                str(d["obs_sha256"]), str(d["raw"]), parse_action(json.dumps(d["action"])),
                str(d.get("fallback", "")),
            )  # fmt: skip
        except (KeyError, TypeError, ValueError) as err:
            raise ActionError(f"not a decision ({err})") from err


def apply_action(world: World, agent: str, action: Action) -> None:
    """Make ``action`` happen to ``agent`` (the one place a decision touches the world)."""
    if action.kind == "wait":
        world.wait_person(agent, action.seconds)
    elif action.kind == "go_to":
        world.person_goal(agent, action.x, action.y)
    elif action.kind == "speed_pref":
        world.set_pace_pref(agent, PREFS[action.pref])
    # continue, say and note change nothing in the world


def check_action(world: World, agent: str, action: Action) -> None:
    """Raise ``AgentError`` if ``action`` cannot be applied to ``agent`` as the world is now."""
    if action.kind == "go_to":
        world.check_person_goal(agent, action.x, action.y)
    elif action.kind == "wait":
        i = world.person_index(agent)
        if world.net is not None and world.net.arc_kind[world.p_arc[i]] == walknet.CROSS:
            raise AgentError(f"{agent} is on a crossing and cannot stop there")
    elif action.kind == "speed_pref":
        world.person_index(agent)


# ---- observation -------------------------------------------------------------------------------


def _bearing(dx: float, dy: float, heading: float) -> float:
    """Degrees from the way ``heading`` points to the direction ``(dx, dy)``; left is positive."""
    return round((math.degrees(atan2(dy, dx) - heading) + 180.0) % 360.0 - 180.0, 0)


def observe(world: World, agent: str, memory: str = "") -> dict[str, Any]:
    """What ``agent`` perceives now, as plain numbers and names (rounded, so it hashes stably)."""
    i = world.person_index(agent)
    net = world.net
    assert net is not None
    me = world.people_snapshot()
    px, py, heading = float(me["x"][i]), float(me["y"][i]), float(me["heading"][i])
    kind = {walknet.WALK: "footpath", walknet.CORNER: "corner", walknet.CROSS: "crossing"}[
        int(net.arc_kind[world.p_arc[i]])
    ]
    goal = None
    if world.p_goal[i] >= 0:
        goal = [round(float(v), 1) for v in net.node_xy[world.p_goal[i]]]
    attrs = world.people_attributes()
    others: list[tuple[float, dict[str, Any]]] = []

    def consider(what: str, ids: Sequence[str], snap: dict[str, Any], skip: int = -1) -> None:
        dx, dy = snap["x"] - px, snap["y"] - py
        dist = hypot(dx, dy)
        for k in np.flatnonzero(dist <= NEAR_M):
            if what == "person" and int(k) == skip:
                continue
            entry: dict[str, Any] = {
                "kind": what, "id": ids[int(k)], "dist_m": round(float(dist[k]), 1),
                "bearing_deg": _bearing(float(dx[k]), float(dy[k]), heading),
                "speed": round(float(snap["speed"][k]), 1),
            }  # fmt: skip
            if what == "person":
                entry |= {"group": attrs["group"][int(k)], "role": attrs["role"][int(k)]}
            others.append((float(dist[k]), entry))

    consider("person", world.people_ids, me, skip=i)
    consider("car", world.ids, {**world.snapshot()})
    nearby = [e for _, e in sorted(others, key=lambda t: (t[0], t[1]["id"]))[:NEAR_K]]
    closures = []
    for bx, by in world.barriers[:, :2]:
        dist = hypot(bx - px, by - py)
        if dist <= CLOSURE_M:
            closures.append(
                {"dist_m": round(dist, 1), "bearing_deg": _bearing(bx - px, by - py, heading)}
            )
    waiting = float(world.p_wait[i]) if world.p_next[i] >= 0 else 0.0
    return {
        "agent": agent, "tick": world.tick, "t_s": round(world.tick * SIM_DT, 1),
        "x": round(px, 1), "y": round(py, 1), "heading_deg": round(math.degrees(heading), 0),
        "speed": round(float(me["speed"][i]), 1), "on": kind,
        "waiting_at_kerb_s": round(waiting, 1), "standing_s": round(float(world.p_stop[i]), 1),
        "goal": goal, "arrived": bool(world.p_goal[i] == -2),
        "group": attrs["group"][i], "role": attrs["role"][i],
        "pref": round(float(world.p_pref[i]), 2),
        "nearby": nearby, "closures": closures, "memory": memory,
    }  # fmt: skip


def render(obs: dict[str, Any]) -> str:
    """The observation as the fixed text a model is shown (one template, so prompts cache)."""
    lines = [
        f"You are {obs['agent']}, on foot, at t={obs['t_s']} s.",
        f"Position ({obs['x']}, {obs['y']}) m, heading {obs['heading_deg']:g} deg, speed "
        f"{obs['speed']} m/s, on a {obs['on']}.",
    ]
    if obs["waiting_at_kerb_s"]:
        lines.append(f"You have waited at the kerb for {obs['waiting_at_kerb_s']} s.")
    if obs["standing_s"]:
        lines.append(f"You are standing for another {obs['standing_s']} s.")
    if obs["arrived"]:
        lines.append("You have arrived at your goal.")
    elif obs["goal"]:
        lines.append(f"You are walking to ({obs['goal'][0]}, {obs['goal'][1]}).")
    if obs["group"]:
        lines.append(f"You are in {obs['group']} as {obs['role']}.")
    lines.append(f"Pace preference {obs['pref']}.")
    for e in obs["nearby"]:
        extra = f", {e['role']} of {e['group']}" if e.get("group") else ""
        lines.append(
            f"Near: {e['kind']} {e['id']} {e['dist_m']} m at {e['bearing_deg']:g} deg "
            f"(left is positive), {e['speed']} m/s{extra}."
        )
    for c in obs["closures"]:
        lines.append(f"A road is closed {c['dist_m']} m away at {c['bearing_deg']:g} deg.")
    lines.append(f"Your notes: {obs['memory'] or '(none)'}")
    lines.append(
        'Answer with one JSON object: {"action": "continue"} | {"action": "wait", "seconds": s} '
        '| {"action": "go_to", "x": x, "y": y} | {"action": "speed_pref", "pref": '
        '"slow"|"normal"|"fast"} | {"action": "say", "text": t} | {"action": "note", "text": t}.'
    )
    return "\n".join(lines)


# ---- models ------------------------------------------------------------------------------------


class Model(Protocol):  # a model may also have ``decide_batch`` (``BatchModel``)
    def decide(self, obs: dict[str, Any], prompt: str) -> str:
        """Answer ``prompt`` (the rendering of ``obs``) with a JSON action, as text."""


class NotRecorded(RuntimeError):
    """A ``RecordedModel`` has no decision for this walker at this tick."""


class RecordedModel:
    """Plays a recorded run's decisions back, by walker and tick, whatever the observation is.

    The model of a hosted demo: no server and no agent, and a visitor who changes the world (an
    avatar in the way) does not make a prompt miss, as it would in semula's replay. It answers with
    the recorded raw answer, so what the checks refuse then they refuse again. The run it was
    recorded from reproduces exactly; any other run gets the same actions at the same ticks, each
    still validated against its own world.
    """

    def __init__(self, decisions_jsonl: str) -> None:
        self.by_key: dict[tuple[str, int], str] = {}
        for line in decisions_jsonl.splitlines():
            if line.strip():
                d = Decision.from_dict(json.loads(line))
                self.by_key[(d.agent, d.tick)] = d.raw or json.dumps(d.action.as_dict())
        self.calls = 0

    def decide(self, obs: dict[str, Any], prompt: str) -> str:
        self.calls += 1
        try:
            return self.by_key[(str(obs["agent"]), int(obs["tick"]))]
        except KeyError:
            raise NotRecorded(
                f"no recorded decision for {obs['agent']} at tick {obs['tick']}"
            ) from None


class BatchModel(Protocol):
    """A model that can answer many observations in one request (``SemulaModel``)."""

    def decide_batch(self, items: Sequence[tuple[dict[str, Any], str]]) -> list[str | Exception]:
        """One answer per ``(obs, prompt)``, or the exception that says why there is none."""


class ScriptedModel:
    """A deterministic stand-in for a model: a policy over the observation, at no cost.

    The default policy is a small walker's habits (see ``default_policy``). ``policy`` can be any
    function from an observation to the answer text, including a wrong one, to test fallbacks.
    """

    def __init__(self, policy: Callable[[dict[str, Any]], str] | None = None) -> None:
        self.policy = policy or default_policy
        self.calls = 0

    def decide(self, obs: dict[str, Any], prompt: str) -> str:
        self.calls += 1
        return self.policy(obs)


def default_policy(obs: dict[str, Any]) -> str:
    """Hurry if kept waiting at a kerb, head for the middle of the area when idle, else carry on."""
    if obs["waiting_at_kerb_s"] >= 5.0:
        return json.dumps({"action": "speed_pref", "pref": "fast"})
    if obs["arrived"] or (obs["goal"] is None and obs["on"] == "footpath" and obs["speed"] == 0.0):
        digest = int(hashlib.sha256(f"{obs['agent']}{obs['tick']}".encode()).hexdigest()[:8], 16)
        if digest % 3 == 0:
            return json.dumps({"action": "wait", "seconds": 2.0 + digest % 5})
        return json.dumps({"action": "go_to", "x": 250.0 + digest % 40, "y": 250.0 - digest % 30})
    return json.dumps({"action": "continue"})


# ---- the clock and the budget ------------------------------------------------------------------


@dataclass(frozen=True)
class MindConfig:
    agents: tuple[str, ...]  # the walkers a model decides for
    period_s: float = 10.0  # each asks this often (a timer), spread out by agent
    latency_ticks: int = 5  # an answer acts this many ticks after the observation
    blocked_s: float = 5.0  # also asks when kept waiting at a kerb this long
    calls_per_s: float = 2.0  # the refill of the call budget, per sim-second
    total_calls: int = 100  # the most calls a run makes
    stagger: bool = True  # spread the timers over the period; off asks everyone on the same tick


class Mind:
    """Decides, each tick, which model agents are asked, and returns the decisions to log.

    It reads the world and the model; it never changes the world (``apply_action`` does, on the
    decision's tick, in the run and in its replay alike).
    """

    def __init__(self, config: MindConfig, model: Model) -> None:
        if not config.agents:
            raise ValueError("a mind needs at least one agent")
        if config.period_s < SIM_DT or config.latency_ticks < 1 or config.calls_per_s <= 0:
            raise ValueError("period, latency and budget rate must be positive")
        self.config, self.model = config, model
        self.memory: dict[str, str] = {a: "" for a in config.agents}
        self.calls = 0  # model calls made: never above ``total_calls``
        self.fallbacks = 0
        self.dropped = 0  # requests the budget could not serve
        self._tokens = max(1.0, config.calls_per_s)  # a bucket that starts full
        self._burst = max(1.0, config.calls_per_s)
        self._pending: dict[str, tuple[int, str]] = {}  # agent -> (priority, reason)
        self._last_asked: dict[str, int] = {}
        self._period = max(1, round(config.period_s / SIM_DT))

    def _due(self, world: World) -> None:
        for n, agent in enumerate(self.config.agents):
            if agent in self._pending:
                continue
            i = world.person_index(agent)
            kerb = world.p_next[i] >= 0 and world.p_wait[i] >= self.config.blocked_s
            since = world.tick - self._last_asked.get(agent, -(10**9))
            if kerb and since >= self._period // 2:
                self._pending[agent] = (P_BLOCKED, "blocked")
            elif (world.tick + (n * 7 if self.config.stagger else 0)) % self._period == 0:
                self._pending[agent] = (P_TIMER, "timer")

    def _one(self, obs: dict[str, Any], prompt: str) -> str | Exception:
        try:
            return self.model.decide(obs, prompt)
        except RuntimeError as err:  # a backend with nothing to say (``ModelUnavailable``)
            return err

    def issue(self, world: World) -> list[Decision]:
        """Ask the model for whoever is due and the budget allows; call once a tick, before it."""
        cfg = self.config
        self._tokens = min(self._burst, self._tokens + cfg.calls_per_s * SIM_DT)
        self._due(world)
        chosen: list[tuple[str, str]] = []  # (agent, reason), by priority, within the budget
        for agent, (_, reason) in sorted(self._pending.items(), key=lambda kv: (kv[1][0], kv[0])):
            if self.calls >= cfg.total_calls or self._tokens < 1.0:
                break
            self._tokens -= 1.0
            self.calls += 1
            chosen.append((agent, reason))
        asked = [(observe(world, a, self.memory[a]), a) for a, _ in chosen]
        items = [(obs, render(obs)) for obs, _ in asked]
        answers: list[str | Exception]
        if hasattr(self.model, "decide_batch"):
            answers = self.model.decide_batch(items)
        else:
            answers = [self._one(obs, prompt) for obs, prompt in items]
        out: list[Decision] = []
        for (agent, reason), (_, prompt), got in zip(chosen, items, answers, strict=True):
            raw = got if isinstance(got, str) else ""
            action, why = Action(), ""
            try:
                if isinstance(got, Exception):
                    raise ActionError(f"no answer: {got}")
                action = parse_action(raw)
                check_action(world, agent, action)
            except (ActionError, AgentError) as err:
                action, why = Action(), str(err)
                self.fallbacks += 1
            if action.kind == "note":
                self.memory[agent] = action.text
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            out.append(Decision(world.tick, world.tick + cfg.latency_ticks, agent, reason, digest,
                                raw[:RAW_MAX], action, why))  # fmt: skip
            self._last_asked[agent] = world.tick
        served = {d.agent for d in out}
        for agent in served:
            del self._pending[agent]
        if self.calls >= cfg.total_calls:  # nothing more will ever be served
            self.dropped += len(self._pending)
            self._pending.clear()
        return out


__all__ = [
    "ACTIONS", "Action", "ActionError", "BatchModel", "Decision", "Mind", "MindConfig", "Model",
    "NotRecorded", "RecordedModel", "ScriptedModel",
    "apply_action", "check_action", "default_policy", "observe", "parse_action", "render",
]  # fmt: skip
