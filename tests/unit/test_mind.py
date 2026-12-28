"""Model agents: a closed action set, a sim-time budget, and decisions that replay (FRK-201)."""

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, mind, scenario, sim, simrun
from fraktal.agents import AgentError

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {"road_class": ["arterial"], "width_m": [12.0], "bridge": [0.0]},
    geometry=[LineString([(0, 250), (600, 250)])],
)
GRAPH = agents.build_graph(STREET, BOUNDS)
ZEBRA = markings.Zebra(150.0, 250.0, 1.0, 0.0, 12.0, "arterial")
CONFIG = sim.SimConfig(
    traffic=agents.TrafficConfig(cars_per_km=20.0), people_per_km=40.0, group_share=0.3,
    group_size=(2, 3), duration_s=120.0, stops_per_min=0.0,
)  # fmt: skip


def _world() -> sim.World:
    return sim.World(GRAPH, 4, CONFIG, [ZEBRA])


def _tick(m: mind.Mind, w: sim.World) -> list[mind.Decision]:
    """Ask for this tick's decisions, then step the world."""
    out = m.issue(w)
    w.step()
    return out


def _alone(w: sim.World, n: int) -> list[str]:
    return [p for k, p in enumerate(w.people_ids) if w.p_lead[k] < 0 or w.p_lead[k] == k][:n]


@pytest.mark.parametrize(
    ("text", "ok"),
    [
        ('{"action": "continue"}', mind.Action("continue")),
        ('{"action": "wait", "seconds": 3}', mind.Action("wait", seconds=3.0)),
        ('{"action": "go_to", "x": 12.5, "y": 40}', mind.Action("go_to", x=12.5, y=40.0)),
        ('{"action": "speed_pref", "pref": "fast"}', mind.Action("speed_pref", pref="fast")),
        ('{"action": "say", "text": "hello"}', mind.Action("say", text="hello")),
        ('{"action": "note", "text": "shop east"}', mind.Action("note", text="shop east")),
    ],
)  # fmt: skip
def test_the_closed_action_set_parses(text: str, ok: mind.Action) -> None:
    assert mind.parse_action(text) == ok
    assert mind.parse_action(json.dumps(ok.as_dict())) == ok  # it round-trips


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("walk north", "not JSON"),
        ("[1]", "answer with an object"),
        ('{"act": "wait"}', "answer with an object"),
        ('{"action": "dance"}', "unknown action"),
        ('{"action": "follow", "agent": "person-0001"}', "not available yet"),
        ('{"action": "join", "group": "group-0000"}', "not available yet"),
        ('{"action": "wait"}', "needs seconds"),
        ('{"action": "wait", "seconds": 0}', "outside"),
        ('{"action": "wait", "seconds": 9999}', "outside"),
        ('{"action": "wait", "seconds": "3"}', "must be a number"),
        ('{"action": "wait", "seconds": true}', "must be a number"),
        ('{"action": "go_to", "x": 1}', "needs y"),
        ('{"action": "go_to", "x": 1, "y": 2, "z": 3}', "not z"),
        ('{"action": "go_to", "x": NaN, "y": 2}', "must be a number"),
        ('{"action": "speed_pref", "pref": "warp"}', "pref must be one of"),
        ('{"action": "say", "text": ""}', "text must be"),
        ('{"action": "say", "text": "' + "x" * 201 + '"}', "text must be"),
        ('{"action": "continue", "seconds": 1}', "takes no parameters"),
    ],
)  # fmt: skip
def test_anything_else_is_refused_with_a_reason(text: str, why: str) -> None:
    with pytest.raises(mind.ActionError, match=why):
        mind.parse_action(text)


def test_an_observation_is_numbers_and_names_in_a_fixed_text() -> None:
    w = _world()
    agent = _alone(w, 1)[0]
    w.step(30)
    obs = mind.observe(w, agent, memory="shop is east")
    again = mind.observe(w, agent, memory="shop is east")
    assert obs == again and mind.render(obs) == mind.render(again)
    assert obs["agent"] == agent and obs["tick"] == 30 and obs["t_s"] == 3.0
    assert obs["on"] in ("footpath", "corner", "crossing") and obs["memory"] == "shop is east"
    assert len(obs["nearby"]) <= mind.NEAR_K
    assert all(e["dist_m"] <= mind.NEAR_M for e in obs["nearby"])
    assert [e["dist_m"] for e in obs["nearby"]] == sorted(e["dist_m"] for e in obs["nearby"])
    text = mind.render(obs)
    assert text.startswith(f"You are {agent}, on foot, at t=3.0 s.")
    assert "Your notes: shop is east" in text and text.endswith('{"action": "note", "text": t}.')
    w.step(1)
    assert mind.render(mind.observe(w, agent)) != text  # it follows the world


def test_bearings_are_relative_to_the_way_the_agent_faces_and_closures_are_listed() -> None:
    assert mind._bearing(0.0, 5.0, 0.0) == 90.0 and mind._bearing(0.0, -5.0, 0.0) == -90.0
    assert mind._bearing(-5.0, 0.0, 0.0) == -180.0 and mind._bearing(5.0, 0.0, np.pi) == -180.0
    w = _world()
    agent = _alone(w, 1)[0]
    assert mind.observe(w, agent)["closures"] == []
    w.close_road(300.0, 250.0)
    now = w.people_snapshot()
    i = w.person_index(agent)
    near = float(np.hypot(300.0 - now["x"][i], 250.0 - now["y"][i])) <= mind.CLOSURE_M
    assert bool(mind.observe(w, agent)["closures"]) == near
    w.barriers[0, :2] = [
        now["x"][i] + 10.0 * np.cos(now["heading"][i]),
        now["y"][i] + 10.0 * np.sin(now["heading"][i]),
    ]
    ahead = mind.observe(w, agent)["closures"]
    assert ahead == [{"dist_m": 10.0, "bearing_deg": 0.0}]


def test_actions_act_on_the_walker_and_a_member_is_asked_through_the_leader() -> None:
    w = _world()
    lone = _alone(w, 1)[0]
    i = w.person_index(lone)
    base = float(w.p_pace[i])
    mind.apply_action(w, lone, mind.Action("speed_pref", pref="fast"))
    assert w.p_pace[i] == pytest.approx(base * 1.3)
    mind.apply_action(w, lone, mind.Action("speed_pref", pref="normal"))
    assert w.p_pace[i] == pytest.approx(base)
    mind.apply_action(w, lone, mind.Action("wait", seconds=4.0))
    assert w.p_stop[i] == 4.0
    mind.apply_action(w, lone, mind.Action("say", text="hi"))  # nothing in the world changes
    before = w.sim_sha256
    mind.apply_action(w, lone, mind.Action("go_to", x=590.0, y=float(w.people_snapshot()["y"][i])))
    assert w.p_goal[i] >= 0 and w.sim_sha256 == before
    member = next(p for k, p in enumerate(w.people_ids) if w.p_lead[k] >= 0 and w.p_lead[k] != k)
    with pytest.raises(AgentError, match="ask the leader"):
        w.person_index(member)
    with pytest.raises(AgentError, match="no such person"):
        w.person_index("person-9999")
    with pytest.raises(AgentError, match="pace preference"):
        w.set_pace_pref(lone, 3.0)
    with pytest.raises(AgentError, match="no footpath corner"):
        w.check_person_goal(lone, 5000.0, 5000.0)


def _run_with(
    tmp_path: Path, policy: Any, cfg: mind.MindConfig, ticks: int = 900
) -> tuple[dict[str, Any], mind.Mind, Path]:
    out = tmp_path / "run"
    writer = simrun.RunWriter(GRAPH, 4, CONFIG, out, [ZEBRA], checkpoint_every=300)
    m = mind.Mind(cfg, mind.ScriptedModel(policy))
    try:
        for _ in range(ticks):
            for d in m.issue(writer.world):
                writer.schedule_decision(d)
            writer.step()
        record = writer.finish()
    finally:
        writer.close()
    return record, m, out


def _habits(obs: dict[str, Any]) -> str:
    """Every kind of answer in turn, including ones the sim must refuse."""
    n = obs["tick"] // 10
    answers = [
        {"action": "speed_pref", "pref": "slow" if n % 2 else "fast"},
        {"action": "wait", "seconds": 2.0},
        {"action": "go_to", "x": 150.0, "y": obs["y"]},  # the zebra's corner
        {"action": "note", "text": f"saw {len(obs['nearby'])} nearby"},
        {"action": "say", "text": "good morning"},
        {"action": "follow", "agent": "person-0001"},  # not available yet
        {"action": "go_to", "x": 9e5, "y": 9e5},  # no corner near
    ]
    if n % 11 == 0:
        return "I think I will go for a walk"  # not JSON
    return json.dumps(answers[n % len(answers)])


def test_decisions_are_logged_with_the_tick_they_act_at_and_replay_needs_no_model(
    tmp_path: Path,
) -> None:
    w = _world()
    cfg = mind.MindConfig(tuple(_alone(w, 3)), period_s=3.0, latency_ticks=5, total_calls=500,
                          calls_per_s=5.0)  # fmt: skip
    record, m, out = _run_with(tmp_path, _habits, cfg)
    lines = [json.loads(x) for x in (out / "decisions.jsonl").read_text().splitlines()]
    assert len(lines) > 20 and m.fallbacks > 3 and record["decisions_sha256"]
    assert all(d["apply_tick"] == d["tick"] + 5 for d in lines)
    assert [d["apply_tick"] for d in lines] == sorted(d["apply_tick"] for d in lines)
    refused = [d for d in lines if d["fallback"]]
    assert {d["action"]["action"] for d in refused} == {"continue"}
    reasons = " ".join(d["fallback"] for d in refused)
    assert (
        "not JSON" in reasons and "not available yet" in reasons and "no footpath corner" in reasons
    )
    assert any(
        d["raw"] == "I think I will go for a walk" for d in refused
    )  # the raw answer is kept
    kinds = {d["action"]["action"] for d in lines if not d["fallback"]}
    assert {"speed_pref", "wait", "go_to", "note", "say"} <= kinds
    # no model, no policy: just the run directory
    replay = simrun.replay(GRAPH, out, crossings=[ZEBRA])
    assert replay["sim_sha256"] == record["sim_sha256"]
    resumed = simrun.replay(GRAPH, out, from_tick=600, crossings=[ZEBRA])
    assert resumed["sim_sha256"] == record["sim_sha256"]
    plain = simrun.run(GRAPH, 4, CONFIG, 900, tmp_path / "plain", crossings=[ZEBRA])
    assert plain["sim_sha256"] != record["sim_sha256"]  # the model agents did change the run
    cars, people = simrun.bake(GRAPH, out, 5.0, [ZEBRA])
    assert people.x.shape[1] == 451 and cars.x.shape[1] == 451  # a bake replays the decisions too
    (out / "decisions.jsonl").write_text(
        out.joinpath("decisions.jsonl").read_text().replace("slow", "fast")
    )
    with pytest.raises(simrun.RunError, match="decisions.jsonl was changed"):
        simrun.replay(GRAPH, out, crossings=[ZEBRA])


def test_the_call_budget_is_in_sim_time_and_never_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    def no_wall_clock() -> float:
        raise AssertionError("the budget must not read the wall clock")

    for name in ("time", "monotonic", "perf_counter"):
        monkeypatch.setattr(time, name, no_wall_clock)
    w = _world()
    cfg = mind.MindConfig(tuple(_alone(w, 6)), period_s=1.0, latency_ticks=2, calls_per_s=1.5,
                          total_calls=40, blocked_s=0.0)  # fmt: skip
    m = mind.Mind(cfg, mind.ScriptedModel(lambda obs: '{"action": "continue"}'))
    issued: list[int] = []
    for _ in range(1200):  # six agents want an answer every second; the budget allows 1.5
        issued += [d.tick for d in _tick(m, w)]
    assert m.calls == len(issued) == 40  # the total ceiling, reached and not passed
    burst = max(1.0, cfg.calls_per_s)
    for start in range(0, 1200 - 100, 25):  # any 10 sim-seconds hold at most burst + rate * 10
        window = [t for t in issued if start <= t < start + 100]
        assert len(window) <= burst + cfg.calls_per_s * 10.0 + 1e-9
    assert issued == sorted(issued) and m.dropped > 0
    again = mind.Mind(cfg, mind.ScriptedModel(lambda obs: '{"action": "continue"}'))
    w2 = _world()
    redo = [d.tick for _ in range(1200) for d in _tick(again, w2)]
    assert redo == issued  # the same ticks every time: nothing depends on how fast anything ran


def test_someone_kept_waiting_at_a_kerb_is_asked_before_a_timer(tmp_path: Path) -> None:
    w = _world()
    a, b = _alone(w, 2)
    cfg = mind.MindConfig((a, b), period_s=10.0, calls_per_s=1.0, total_calls=10, blocked_s=5.0)
    m = mind.Mind(cfg, mind.ScriptedModel(lambda obs: '{"action": "continue"}'))
    ib = w.person_index(b)
    cross = int(np.flatnonzero(w.net.arc_kind == 2)[0])  # type: ignore[union-attr]
    w.p_next[ib], w.p_wait[ib] = cross, 6.0  # b has waited at a kerb for six seconds
    for k, d in enumerate(m.issue(w)):
        assert k == 0 and d.agent == b and d.reason == "blocked"  # one token: b goes first
    assert m.calls == 1
    w.step(60)  # a's timer comes round while b is still asked (its kerb wait goes on)
    served = [(d.agent, d.reason) for _ in range(400) for d in _tick(m, w)]
    assert ("a", "timer") not in served and any(r == "timer" for _, r in served)


def test_a_scenario_with_model_agents_runs_replays_and_counts_its_calls(tmp_path: Path) -> None:
    text = """
scenario: heroes
duration_s: 90
seed: 4
world: {size_m: 600}
traffic: {cars_per_km: 20}
people: {per_km: 40, group_share: 0.3, group_size: [2, 3]}
mind:
  heroes: 3
  period_s: 4
  latency_s: 0.5
  budget: {calls_per_s: 1, total_calls: 25}
metrics: [mean_speed, model_calls, model_fallbacks]
"""
    spec = scenario.parse(text)
    assert spec.mind is not None and spec.mind.heroes == 3 and spec.mind.total_calls == 25
    config = spec.config()
    done = scenario.run(spec, GRAPH, config, tmp_path / "r", [ZEBRA])
    assert done["metrics"]["model_calls"] == 25  # the budget was the limit, and it held
    assert (
        simrun.replay(GRAPH, tmp_path / "r", crossings=[ZEBRA])["sim_sha256"]
        == (done["run"]["sim_sha256"])
    )
    lines = (tmp_path / "r" / "decisions.jsonl").read_text().splitlines()
    assert 0 < len(lines) <= 25
    for bad, key in (
        ("mind: {}", "mind.agents"),
        ("mind: {heroes: 2, agents: [person-0001]}", "mind.agents"),
        ("mind: {heroes: 0}", "mind.heroes"),
        ("mind: {heroes: 2, budget: {total_calls: -1}}", "mind.budget.total_calls"),
        ("mind: {heroes: 2, model: gpt}", "mind.model"),
        ("mind: {heroes: 2, tempo: 3}", "mind.tempo"),
    ):
        with pytest.raises(scenario.ScenarioError, match=key.replace(".", r"\.")):
            scenario.parse("scenario: x\n" + bad + "\n")
    ghost = scenario.parse("scenario: x\nmind: {agents: [person-9999]}\n")
    with pytest.raises(scenario.ScenarioError, match=r"mind\.agents\[0\]: no such person"):
        scenario.run(ghost, GRAPH, ghost.config(), tmp_path / "g", [ZEBRA])
    w = sim.World(GRAPH, 0, config, [ZEBRA])
    follower = next(p for k, p in enumerate(w.people_ids) if w.p_lead[k] >= 0 and w.p_lead[k] != k)
    shy = scenario.parse(
        f"scenario: x\npeople: {{per_km: 40, group_share: 0.3}}\nmind: {{agents: [{follower}]}}\n"
    )
    with pytest.raises(scenario.ScenarioError, match=r"mind\.agents\[0\]: .* follows a leader"):
        scenario.run(shy, GRAPH, shy.config(), tmp_path / "s", [ZEBRA])
    assert not (tmp_path / "g").exists() and not (tmp_path / "s").exists()


def test_a_recorded_model_plays_decisions_back_by_walker_and_tick(tmp_path: Path) -> None:
    w = _world()
    cfg = mind.MindConfig(tuple(_alone(w, 3)), period_s=3.0, latency_ticks=5, total_calls=500,
                          calls_per_s=5.0)  # fmt: skip
    record, _, out = _run_with(tmp_path, _habits, cfg)
    text = (out / "decisions.jsonl").read_text()
    # the same run, answered from the file alone: the same hash
    again = tmp_path / "again"
    writer = simrun.RunWriter(GRAPH, 4, CONFIG, again, [ZEBRA], checkpoint_every=300)
    m = mind.Mind(cfg, mind.RecordedModel(text))
    try:
        for _ in range(900):
            for d in m.issue(writer.world):
                writer.schedule_decision(d)
            writer.step()
        second = writer.finish()
    finally:
        writer.close()
    assert second["sim_sha256"] == record["sim_sha256"]
    assert (again / "decisions.jsonl").read_text() == text
    assert m.fallbacks > 0  # the refused answers were refused again, for the same reasons
    # another world (an avatar in it) still gets the recorded actions at the recorded ticks
    other = _world()
    other.set_avatar(300.0, 250.0, 0.0, 0.0)
    m2 = mind.Mind(cfg, mind.RecordedModel(text))
    got = [d for _ in range(100) for d in _tick(m2, other)]
    assert got and all(d.agent in cfg.agents for d in got)
    # a walker or tick with nothing recorded is "no answer", not a guess
    lone = mind.RecordedModel("")
    with pytest.raises(mind.NotRecorded, match="no recorded decision"):
        lone.decide({"agent": "person-0000", "tick": 0}, "")
    quiet = mind.Mind(cfg, lone)
    first = quiet.issue(_world())
    assert first and all(d.fallback.startswith("no answer: no recorded") for d in first)
    assert {d.action.kind for d in first} == {"continue"}
