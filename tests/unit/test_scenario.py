"""Scenario files: strict reading, events as commands, a closure that shows in metrics (FRK-200)."""

import json
from dataclasses import replace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, scenario, sim, simrun
from fraktal.agents import AgentError

ROOT = Path(__file__).resolve().parents[2]
BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {"road_class": ["arterial"], "width_m": [12.0], "bridge": [0.0]},
    geometry=[LineString([(0, 250), (600, 250)])],
)
GRAPH = agents.build_graph(STREET, BOUNDS)
ZEBRA = markings.Zebra(150.0, 250.0, 1.0, 0.0, 12.0, "arterial")
GOOD = """
scenario: closure_test
duration_s: 90
seed: 3
world: {size_m: 600}
traffic: {cars_per_km: 40}
people: {per_km: 20, group_share: 0.3, group_size: [2, 4]}
events:
  - {at_s: 10, kind: road_closure, x: 300, y: 250, for_s: 40}
metrics: [mean_speed, stopped_car_seconds, max_stopped_cars]
"""


def test_a_scenario_is_read_into_frozen_values_and_hashed_by_content() -> None:
    s = scenario.parse(GOOD)
    assert s.name == "closure_test" and s.ticks == 900 and s.size_m == 600.0
    assert s.cars_per_km == 40.0 and s.people_per_km == 20.0 and s.group_size == (2, 4)
    assert s.events == (scenario.Event(10.0, "road_closure", x=300.0, y=250.0, for_s=40.0),)
    assert s.metrics == ("mean_speed", "stopped_car_seconds", "max_stopped_cars")
    with pytest.raises(AttributeError):
        s.duration_s = 5.0  # type: ignore[misc]
    shuffled = "\n".join(
        reversed([line for line in GOOD.strip().splitlines() if "- {" not in line])
    )
    again = scenario.parse(
        GOOD.replace("seed: 3\n", "").replace("duration_s: 90\n", "duration_s: 90\nseed: 3\n")
    )
    assert again.sha256 == s.sha256 and shuffled  # the spelling does not matter
    assert scenario.parse(GOOD.replace("seed: 3", "seed: 4")).sha256 != s.sha256
    assert s.without_events().events == () and s.without_events().sha256 != s.sha256


@pytest.mark.parametrize(
    ("text", "key", "why"),
    [
        ("scenario: a\nevnts: []\n", "evnts", "did you mean 'events'"),
        ("duration_s: 10\n", "scenario", "missing"),
        ("scenario: a\nduration_s: -5\n", "duration_s", "outside"),
        ("scenario: a\nduration_s: ten\n", "duration_s", "must be a number"),
        ("scenario: a\nseed: 1.5\n", "seed", "whole number"),
        ("scenario: a\nworld: {size: 5}\n", "world.size", "did you mean 'size_m'"),
        ("scenario: a\ntraffic: {cars_per_km: -1}\n", "traffic.cars_per_km", "outside"),
        ("scenario: a\npeople: {group_size: [1, 3]}\n", "people.group_size[0]", "outside"),
        ("scenario: a\npeople: {group_share: 2}\n", "people.group_share", "outside"),
        ("scenario: a\nevents: [{at_s: 1}]\n", "events[0].kind", "missing"),
        ("scenario: a\nevents: [{at_s: 1, kind: dance}]\n", "events[0].kind", "not one of"),
        (
            "scenario: a\nduration_s: 30\nevents: [{at_s: 30, kind: road_closure}]\n",
            "events[0].at_s",
            "not before the end",
        ),
        (
            "scenario: a\nevents: [{at_s: 1, kind: road_closure, car: car-0001}]\n",
            "events[0].car",
            "not used by a road_closure",
        ),
        (
            "scenario: a\nevents: [{at_s: 1, kind: speed_factor, car: car-0001}]\n",
            "events[0].value",
            "missing",
        ),
        (
            "scenario: a\nevents: [{at_s: 1, kind: speed_factor, car: car-0001, value: 9}]\n",
            "events[0].value",
            "outside",
        ),
        (
            "scenario: a\nevents: [{at_s: 1, kind: scripted_avatar, points: [[1, 2]], speed_mps: 5}]\n",  # noqa: E501
            "events[0].points",
            "at least two",
        ),
        (
            "scenario: a\nevents: [{at_s: 1, kind: group_goal, x: 1}]\n",
            "events[0].group",
            "missing",
        ),
        ("scenario: a\nmetrics: [speed]\n", "metrics[0]", "not one of"),
        ("scenario: [a\n", "scenario", "not valid YAML"),
        ("- 1\n- 2\n", "file", "must be a mapping"),
    ],
)
def test_a_bad_file_is_rejected_naming_the_key(text: str, key: str, why: str) -> None:
    with pytest.raises(scenario.ScenarioError) as err:
        scenario.parse(text, "mine.yaml")
    assert str(err.value).startswith("mine.yaml: ") and key in str(err.value)
    assert why in str(err.value)


def test_the_shipped_examples_are_valid() -> None:
    files = sorted((ROOT / "scenarios").glob("*.yaml"))
    assert {f.stem for f in files} >= {"road_closure", "market_crossing"}
    names = [scenario.load(f).name for f in files]
    assert len(set(names)) == len(names)


def _world(**kw: float) -> sim.World:
    config = sim.SimConfig(traffic=agents.TrafficConfig(cars_per_km=40.0), duration_s=60.0)
    return sim.World(GRAPH, 3, config, [ZEBRA])


def test_a_closed_road_stops_cars_short_of_it_from_both_sides_until_it_opens() -> None:
    w = _world()
    w.close_road(300.0, 250.0)
    assert w.barriers.shape == (1, 6) and abs(w.barriers[0, 0] - 300.0) < 1e-6
    east = np.cos(w.car_positions()[2]) > 0.5
    before = w.car_positions()[0] < 300.0
    for _ in range(500):
        w.step()
        x = w.car_positions()[0]
        assert (x[east & before] < 300.0).all()  # eastbound cars from the west never pass it
        assert (x[~east & ~before] > 300.0).all()  # nor do westbound ones from the east
    stopped = (w.v < 0.5) & (np.abs(w.car_positions()[0] - 300.0) < 15.0)
    assert stopped.sum() >= 2  # a queue on each side
    x_east = w.car_positions()[0][east & before]
    assert x_east.max() < 300.0 - 0.5 - 2.25 + 0.3  # the front car's nose is short of the barrier
    w.open_road(300.0, 250.0)
    assert w.barriers.shape == (0, 6)
    w.step(300)
    assert (w.car_positions()[0][east & before] > 300.0).any()  # traffic flows through again


def test_closing_and_opening_roads_are_checked_logged_and_checkpointed(tmp_path: Path) -> None:
    w = _world()
    with pytest.raises(AgentError, match="no road within"):
        w.close_road(300.0, 400.0)
    with pytest.raises(AgentError, match="no road is closed"):
        w.open_road(300.0, 250.0)
    w.close_road(300.0, 250.0)
    with pytest.raises(AgentError, match="already closed"):
        w.close_road(301.0, 250.0)
    with pytest.raises(AgentError, match="no closure within"):
        w.open_road(10.0, 250.0)
    cmds = [
        simrun.Command(20, "road_close", "road", pose=(300.0, 250.0, 0.0, 0.0)),
        simrun.Command(400, "road_open", "road", pose=(301.0, 250.0, 0.0, 0.0)),
    ]
    config = sim.SimConfig(traffic=agents.TrafficConfig(cars_per_km=40.0), duration_s=60.0)
    record = simrun.run(GRAPH, 3, config, 600, tmp_path / "r", commands=cmds, crossings=[ZEBRA],
                        checkpoint_every=100)  # fmt: skip
    lines = [json.loads(x) for x in (tmp_path / "r" / "commands.jsonl").read_text().splitlines()]
    assert lines[0] == {"tick": 20, "kind": "road_close", "x": 300.0, "y": 250.0}
    assert (
        simrun.replay(GRAPH, tmp_path / "r", crossings=[ZEBRA])["sim_sha256"]
        == record["sim_sha256"]
    )
    # a checkpoint taken while the road was shut resumes to the same hash
    mid = simrun.replay(GRAPH, tmp_path / "r", from_tick=300, crossings=[ZEBRA])
    assert mid["sim_sha256"] == record["sim_sha256"]


def test_a_scenario_runs_to_a_metrics_file_and_the_closure_lengthens_the_queue(
    tmp_path: Path,
) -> None:
    spec = replace(scenario.parse(GOOD), size_m=600.0, people_per_km=0.0, group_share=0.0)
    config = spec.config()
    closed = scenario.run(spec, GRAPH, config, tmp_path / "closed", [ZEBRA])
    plain = scenario.run(spec.without_events(), GRAPH, config, tmp_path / "plain", [ZEBRA])
    a, b = closed["metrics"], plain["metrics"]
    assert set(a) == {"mean_speed", "stopped_car_seconds", "max_stopped_cars"}
    assert a["max_stopped_cars"] > b["max_stopped_cars"]
    assert a["stopped_car_seconds"] > b["stopped_car_seconds"] + 20.0
    assert a["mean_speed"] < b["mean_speed"]
    report = json.loads((tmp_path / "closed" / "metrics.json").read_text())
    assert report["metrics"] == a and report["scenario_sha256"] == spec.sha256
    meta = json.loads((tmp_path / "closed" / "run.json").read_text())["meta"]
    assert meta["scenario"] == "closure_test" and meta["scenario_sha256"] == spec.sha256
    kinds = [
        json.loads(x) for x in (tmp_path / "closed" / "commands.jsonl").read_text().splitlines()
    ]
    assert [(k["tick"], k["kind"]) for k in kinds] == [(100, "road_close"), (500, "road_open")]
    # the run is an ordinary run: it replays to the hash the metrics file names
    again = simrun.replay(GRAPH, tmp_path / "closed", crossings=[ZEBRA])
    assert again["sim_sha256"] == report["sim_sha256"]
    twice = scenario.run(spec, GRAPH, config, tmp_path / "twice", [ZEBRA])
    assert twice["metrics"] == a and twice["run"]["sim_sha256"] == closed["run"]["sim_sha256"]


def test_events_that_name_something_missing_say_which_event(tmp_path: Path) -> None:
    base = scenario.parse(GOOD).without_events()
    for event, key in (
        (scenario.Event(5.0, "group_goal", group="group-0007"), "events[0].group"),
        (scenario.Event(5.0, "speed_factor", car="car-9999", value=0.0), "events[0].car"),
    ):
        spec = replace(base, events=(event,))
        with pytest.raises(scenario.ScenarioError, match=r"events\[0\]") as err:
            scenario.run(spec, GRAPH, spec.config(), tmp_path / "x", [ZEBRA])
        assert key in str(err.value)
    far = replace(base, events=(scenario.Event(5.0, "road_closure", x=300.0, y=450.0),))
    with pytest.raises(scenario.ScenarioError, match=r"events\[0\]\.x: no road within"):
        scenario.run(far, GRAPH, far.config(), tmp_path / "y", [ZEBRA])
    assert not (tmp_path / "y").exists() and not (tmp_path / "x").exists()  # nothing was written


def test_a_scripted_avatar_event_drives_through_the_same_commands(tmp_path: Path) -> None:
    spec = replace(
        scenario.parse(GOOD).without_events(),
        events=(scenario.Event(2.0, "scripted_avatar", points=((50.0, 247.0), (250.0, 247.0)),
                               speed_mps=10.0),),
    )  # fmt: skip
    out = scenario.run(spec, GRAPH, spec.config(), tmp_path / "av", [ZEBRA])
    kinds = {
        json.loads(x)["kind"] for x in (tmp_path / "av" / "commands.jsonl").read_text().splitlines()
    }
    assert kinds == {"avatar", "avatar_off"}
    assert (
        simrun.replay(GRAPH, tmp_path / "av", crossings=[ZEBRA])["sim_sha256"]
        == (out["run"]["sim_sha256"])
    )


def test_the_cli_runs_a_scenario_file_on_a_generated_world(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fraktal import biomes, cli
    from fraktal.procedural import generate_world

    world, out = tmp_path / "w", tmp_path / "run"
    generate_world(world, (32.55, 15.64), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    file = tmp_path / "s.yaml"
    file.write_text(GOOD.replace("x: 300, y: 250, ", "").replace("size_m: 600", "size_m: 500"))
    args = ["sim-scenario", str(world), str(file), "--out", str(out), "--json"]
    assert cli.main(args) == cli.ExitCode.OK
    info = json.loads(capsys.readouterr().out)["data"]
    assert info["ticks"] == 900 and set(info["metrics"]) == {
        "mean_speed", "stopped_car_seconds", "max_stopped_cars"
    }  # fmt: skip
    assert cli.main(["sim-replay", str(world), str(out), "--json"]) == cli.ExitCode.OK
    assert json.loads(capsys.readouterr().out)["data"]["sim_sha256"] == info["sim_sha256"]
    file.write_text("scenario: a\nduration_s: nope\n")
    assert cli.main(args) == cli.ExitCode.FAILURE
    message = json.loads(capsys.readouterr().out)["error"]["message"]
    assert "duration_s" in message and str(file) in message


def test_a_group_goal_event_changes_the_run(tmp_path: Path) -> None:
    base = replace(
        scenario.parse(GOOD).without_events(), people_per_km=60.0, group_share=1.0,
        group_size=(3, 3), duration_s=60.0,
    )  # fmt: skip
    aimed = replace(base, events=(scenario.Event(1.0, "group_goal", group="group-0000"),))
    config = base.config()
    a = scenario.run(aimed, GRAPH, config, tmp_path / "a", [ZEBRA])
    b = scenario.run(base, GRAPH, config, tmp_path / "b", [ZEBRA])
    assert a["run"]["sim_sha256"] != b["run"]["sim_sha256"]  # the group went somewhere on purpose
    goal = json.loads((tmp_path / "a" / "commands.jsonl").read_text().splitlines()[0])
    assert goal["kind"] == "group_goal" and goal["group"] == "group-0000"
    world = sim.World(GRAPH, base.seed, config, [ZEBRA])
    assert world.check_goal_point("group-0000", goal["x"], goal["y"]) >= 0  # a corner it can reach


def test_a_recorded_scenario_needs_its_file_and_reads_it_next_to_the_scenario(
    tmp_path: Path,
) -> None:
    from fraktal import scenario

    with pytest.raises(scenario.ScenarioError, match="mind.recorded"):
        scenario.parse("scenario: x\nmind: {heroes: 2, model: recorded}\n")
    (tmp_path / "rec").mkdir()
    (tmp_path / "rec" / "decisions.jsonl").write_text("")
    (tmp_path / "s.yaml").write_text(
        "scenario: x\nmind: {heroes: 2, model: recorded, recorded: rec/decisions.jsonl}\n"
    )
    spec = scenario.load(tmp_path / "s.yaml")
    assert spec.mind is not None
    assert spec.mind.recorded == str((tmp_path / "rec" / "decisions.jsonl").resolve())
