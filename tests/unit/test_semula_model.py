"""The semula backend: record with an answerer, replay with none, batch a crowd (FRK-202).

A small local HTTP server stands in for semula: in record mode it answers from a function and
remembers the answer, in replay mode it answers from memory and refuses what it never saw (424).
"""

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, mind, scenario, sim, simrun
from fraktal.semula_model import ModelUnavailable, SemulaModel, batch_prompt, split_answers

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {"road_class": ["arterial"], "width_m": [12.0], "bridge": [0.0]},
    geometry=[LineString([(0, 250), (600, 250)])],
)
GRAPH = agents.build_graph(STREET, BOUNDS)
ZEBRA = markings.Zebra(150.0, 250.0, 1.0, 0.0, 12.0, "arterial")


def _world() -> sim.World:
    config = sim.SimConfig(
        traffic=agents.TrafficConfig(cars_per_km=20.0), people_per_km=40.0, group_share=0.3,
        group_size=(2, 3), duration_s=120.0, stops_per_min=0.0,
    )  # fmt: skip
    return sim.World(GRAPH, 4, config, [ZEBRA])


def _alone(w: sim.World, n: int) -> list[str]:
    return [p for k, p in enumerate(w.people_ids) if w.p_lead[k] < 0 or w.p_lead[k] == k][:n]


class FakeSemula:
    def __init__(self) -> None:
        self.mode = "record"
        self.recorded: dict[str, str] = {}
        self.requests: list[str] = []
        self.answerer: Callable[[str], str] = lambda user: '{"action": "continue"}'
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                user = body["messages"][-1]["content"]
                owner.requests.append(user)
                if user in owner.recorded:
                    answer = owner.recorded[user]
                elif owner.mode == "record":
                    answer = owner.recorded[user] = owner.answerer(user)
                else:
                    self.send_response(424)
                    self.end_headers()
                    return
                data = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


def _answer(user: str) -> str:
    """The answerer a Haiku subagent would be: one action per numbered observation."""
    if "Below are" in user:
        n = user.count("### Observation ")
        return json.dumps(
            [
                {"action": "speed_pref", "pref": "fast"}
                if k % 2
                else {"action": "say", "text": "hi"}
                for k in range(n)
            ]
        )
    return '{"action": "speed_pref", "pref": "slow"}'


@pytest.fixture
def semula() -> Iterator[FakeSemula]:
    fake = FakeSemula()
    fake.answerer = _answer
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


def test_a_batch_of_25_observations_is_one_request(semula: FakeSemula) -> None:
    model = SemulaModel(semula.url, batch=25)
    items = [({"agent": f"person-{k:04d}"}, f"You are person-{k:04d}.") for k in range(25)]
    answers = model.decide_batch(items)
    assert model.requests == 1 and len(semula.requests) == 1 and len(answers) == 25
    assert [json.loads(str(a))["action"] for a in answers] == ["say", "speed_pref"] * 12 + ["say"]
    assert semula.requests[0] == batch_prompt([p for _, p in items])
    more = model.decide_batch(items + items[:3])  # 28 items: 25, then 3
    assert model.requests == 3 and len(more) == 28
    assert model.decide_batch([items[0]]) == ['{"action": "speed_pref", "pref": "slow"}']


def test_split_answers_wants_a_list_of_the_right_length() -> None:
    assert split_answers('[{"action": "continue"}, {"action": "say", "text": "x"}]', 2) == [
        '{"action": "continue"}', '{"action": "say", "text": "x"}',
    ]  # fmt: skip
    for bad in ("nope", '{"action": "continue"}', "[1]", "[]"):
        with pytest.raises(ModelUnavailable):
            split_answers(bad, 2)


def test_an_unreachable_or_refusing_server_is_unavailable_not_a_crash(semula: FakeSemula) -> None:
    semula.mode = "replay"
    with pytest.raises(ModelUnavailable, match="nothing recorded"):
        SemulaModel(semula.url).decide({}, "never seen")
    with pytest.raises(ModelUnavailable, match="unreachable"):
        SemulaModel("http://127.0.0.1:1", timeout_s=1.0).decide({}, "x")
    got = SemulaModel(semula.url, batch=2).decide_batch([({}, "a"), ({}, "b"), ({}, "c")])
    assert all(isinstance(g, ModelUnavailable) for g in got)  # each item says why, none raise


def test_the_key_comes_from_the_environment_only(
    semula: FakeSemula, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str | None] = []
    handler: Any = semula.server.RequestHandlerClass
    original = handler.do_POST

    def spy(self: BaseHTTPRequestHandler) -> None:
        seen.append(self.headers.get("Authorization"))
        original(self)

    monkeypatch.setattr(handler, "do_POST", spy)
    monkeypatch.delenv("SEMULA_API_KEY", raising=False)
    SemulaModel(semula.url).decide({}, "p")
    monkeypatch.setenv("SEMULA_API_KEY", "k-test")
    SemulaModel(semula.url).decide({}, "p")
    assert seen == [None, "Bearer k-test"]


SCENARIO = """
scenario: semula_heroes
duration_s: 60
seed: 4
world: {size_m: 600}
traffic: {cars_per_km: 20}
people: {per_km: 40, group_share: 0.3, group_size: [2, 3]}
mind:
  heroes: 4
  period_s: 5
  budget: {calls_per_s: 10, total_calls: 200}
  model: semula
  semula: {project: test, batch: 25}
metrics: [mean_speed, model_calls, model_fallbacks]
"""


def test_record_with_an_answerer_then_replay_with_none_matches_the_hash(
    semula: FakeSemula, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEMULA_URL", semula.url)
    spec = scenario.parse(SCENARIO)
    config = spec.config()
    first = scenario.run(spec, GRAPH, config, tmp_path / "a", [ZEBRA])
    assert first["metrics"]["model_calls"] > 4 and first["metrics"]["model_fallbacks"] == 0
    assert len(semula.requests) < first["metrics"]["model_calls"]  # the heroes were batched
    recorded = dict(semula.recorded)
    # replay mode, no answerer at all: only what was recorded can be answered
    semula.mode, semula.answerer = "replay", lambda user: pytest.fail("an answerer was asked")
    semula.requests.clear()
    second = scenario.run(spec, GRAPH, config, tmp_path / "b", [ZEBRA])
    assert second["run"]["sim_sha256"] == first["run"]["sim_sha256"]
    assert (tmp_path / "b" / "decisions.jsonl").read_text() == (
        tmp_path / "a" / "decisions.jsonl"
    ).read_text()
    assert semula.recorded == recorded
    # and the run replays with no server and no model
    semula.server.shutdown()
    again = simrun.replay(GRAPH, tmp_path / "a", crossings=[ZEBRA])
    assert again["sim_sha256"] == first["run"]["sim_sha256"]


def test_an_unrecorded_prompt_falls_back_to_the_rules_and_is_logged(
    semula: FakeSemula, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SEMULA_URL", semula.url)
    semula.mode = "replay"  # nothing was ever recorded
    spec = scenario.parse(SCENARIO)
    done = scenario.run(spec, GRAPH, spec.config(), tmp_path / "r", [ZEBRA])
    calls, fallbacks = done["metrics"]["model_calls"], done["metrics"]["model_fallbacks"]
    assert calls > 0 and fallbacks == calls  # every one refused, none invented
    lines = [json.loads(x) for x in (tmp_path / "r" / "decisions.jsonl").read_text().splitlines()]
    assert {d["action"]["action"] for d in lines} == {"continue"}
    assert all("no answer: nothing recorded" in d["fallback"] and d["raw"] == "" for d in lines)
    plain = scenario.run(
        scenario.parse(SCENARIO.replace("model: semula", "model: scripted")),
        GRAPH, spec.config(), tmp_path / "s", [ZEBRA],
    )  # fmt: skip
    assert plain["metrics"]["model_calls"] == calls  # the same asks, whoever answers


def test_mind_batches_what_it_serves_in_one_tick(semula: FakeSemula) -> None:
    w = _world()
    ids = tuple(_alone(w, 5))
    cfg = mind.MindConfig(ids, period_s=1.0, calls_per_s=10.0, total_calls=50, stagger=False)
    m = mind.Mind(cfg, SemulaModel(semula.url, batch=25))
    got: list[mind.Decision] = []
    for _ in range(31):  # all five are due on ticks 0, 10, 20 and 30: one request each time
        got += m.issue(w)
        w.step()
    assert len(got) == m.calls == 20 and len(semula.requests) == 4
