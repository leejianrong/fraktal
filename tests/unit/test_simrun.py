import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import pytest
from shapely.geometry import LineString

from fraktal import agents, sim, simrun

BOUNDS = (0.0, 0.0, 500.0, 500.0)
ROADS = gpd.GeoDataFrame(
    {
        "road_class": ["arterial", "local", "local"],
        "width_m": [12.0, 6.0, 6.0],
        "bridge": [0.0] * 3,
    },
    geometry=[
        LineString([(0, 250), (500, 250)]),
        LineString([(250, 0), (250, 250)]),
        LineString([(250, 250), (250, 500)]),
    ],
)
CFG = sim.SimConfig(traffic=agents.TrafficConfig(cars_per_km=40.0), duration_s=60.0)
GRAPH = agents.build_graph(ROADS, BOUNDS)
COMMANDS = [
    simrun.Command(120, "speed_factor", "car-0003", 0.0),
    simrun.Command(40, "speed_factor", "car-0001", 0.3),
    simrun.Command(300, "speed_factor", "car-0003", 1.0),
]


@pytest.fixture(scope="module")
def made(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:  # type: ignore[type-arg]
    out = tmp_path_factory.mktemp("run")
    record = simrun.run(GRAPH, 5, CFG, 500, out, commands=COMMANDS, checkpoint_every=200)
    return out, record


def test_a_run_with_commands_replays_to_the_same_hash(made: tuple[Path, dict]) -> None:  # type: ignore[type-arg]
    out, record = made
    assert record["cars"] >= 30 and len(record["sim_sha256"]) == 64
    assert simrun.replay(GRAPH, out)["sim_sha256"] == record["sim_sha256"]
    plain = simrun.run(GRAPH, 5, CFG, 500, out.parent / "plain")
    assert plain["sim_sha256"] != record["sim_sha256"]  # the commands changed the run


def test_replay_can_start_from_a_checkpoint_on_disk(made: tuple[Path, dict]) -> None:  # type: ignore[type-arg]
    out, record = made
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "ckpt_0000200.npz",
        "ckpt_0000400.npz",
    ]
    assert simrun.replay(GRAPH, out, from_tick=200)["sim_sha256"] == record["sim_sha256"]
    with pytest.raises(simrun.RunError, match="no checkpoint"):
        simrun.replay(GRAPH, out, from_tick=300)


def test_the_run_directory_has_its_files(made: tuple[Path, dict]) -> None:  # type: ignore[type-arg]
    out, record = made
    table = pq.read_table(out / "states.parquet")
    assert table.column_names == ["tick", "kind", "agent", "x", "y", "heading", "speed"]
    ticks = sorted(set(table.column("tick").to_pylist()))
    assert ticks[0] == 0 and ticks[-1] == 500 and ticks[1] == 10  # every 10th tick
    assert table.num_rows == len(ticks) * record["cars"]
    lines = (out / "commands.jsonl").read_text().splitlines()
    assert [json.loads(x)["tick"] for x in lines] == [40, 120, 300]  # stored in tick order


def test_a_command_acts_at_its_tick_and_not_before(tmp_path: Path) -> None:
    def speeds(commands: list[simrun.Command]) -> np.ndarray[Any, Any]:
        d = tmp_path / str(len(commands))
        simrun.run(GRAPH, 5, CFG, 130, d, commands=commands, keep_every=1)
        t = pq.read_table(d / "states.parquet").to_pandas()
        return np.asarray(t[t.agent == "car-0003"].sort_values("tick").speed.to_numpy())

    free = speeds([])
    held = speeds([simrun.Command(120, "speed_factor", "car-0003", 0.0)])
    assert free[120] > 1.0  # the car is moving, so a stop would show
    assert np.array_equal(held[:121], free[:121])  # state at tick 120 is untouched
    assert held[121] < free[121]  # the command shows on the very next step
    assert held[130] < free[130] - 0.5


def _log_with(out: Path, text: str) -> None:
    (out / "commands.jsonl").write_text(text)


def test_a_corrupt_or_edited_log_fails_loudly(made: tuple[Path, dict], tmp_path: Path) -> None:  # type: ignore[type-arg]
    out, record = made
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in ("run.json", "commands.jsonl", "decisions.jsonl"):
        (copy / name).write_text((out / name).read_text())
    good = (copy / "commands.jsonl").read_text()
    _log_with(copy, good.replace('"value": 0.3', '"value": 0.4'))
    with pytest.raises(simrun.RunError, match="changed after the run"):
        simrun.replay(GRAPH, copy)
    _log_with(copy, good[: len(good) // 2])  # cut short
    with pytest.raises(simrun.RunError, match="changed after the run"):
        simrun.replay(GRAPH, copy)
    _log_with(copy, good)
    (copy / "run.json").write_text(json.dumps({**record, "sim_sha256": "0" * 64}))
    with pytest.raises(simrun.RunError, match="replay diverged"):
        simrun.replay(GRAPH, copy)
    (copy / "run.json").write_text(json.dumps({**record, "seed": 6}))
    with pytest.raises(simrun.RunError, match="replay diverged"):
        simrun.replay(GRAPH, copy)
    (copy / "run.json").unlink()
    with pytest.raises(simrun.RunError, match="not a finished run"):
        simrun.replay(GRAPH, copy)


def test_replay_on_other_roads_is_refused(made: tuple[Path, dict]) -> None:  # type: ignore[type-arg]
    out, _ = made
    other = agents.build_graph(ROADS.iloc[:2], BOUNDS)
    with pytest.raises(simrun.RunError, match="road graph differs"):
        simrun.replay(other, out)


ids = ["car-0000", "car-0001"]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("not json", r"commands:1: not a command"),
        ('{"tick": 1, "kind": "speed_factor", "car": "car-0000"}', "not a command"),
        ('{"tick": 1, "kind": "teleport", "car": "car-0000", "value": 1}', "unknown kind"),
        ('{"tick": 1, "kind": "speed_factor", "car": "car-9999", "value": 1}', "no such car"),
        ('{"tick": 99, "kind": "speed_factor", "car": "car-0000", "value": 1}', "outside the run"),
        ('{"tick": -1, "kind": "speed_factor", "car": "car-0000", "value": 1}', "outside the run"),
    ],
)
def test_each_kind_of_bad_command_line_is_named(line: str, message: str) -> None:
    with pytest.raises(simrun.RunError, match=message):
        simrun.parse_commands(line, ids, 10)


def test_commands_must_be_in_tick_order_and_values_in_range(tmp_path: Path) -> None:
    two = (
        '{"tick": 5, "kind": "speed_factor", "car": "car-0000", "value": 1}\n'
        '{"tick": 2, "kind": "speed_factor", "car": "car-0000", "value": 1}\n'
    )
    with pytest.raises(simrun.RunError, match=r"commands:2: tick 2 comes after tick 5"):
        simrun.parse_commands(two, ids, 10)
    bad = simrun.Command(1, "speed_factor", "car-0000", 9.0)
    with pytest.raises(simrun.RunError, match="outside 0 to 1.5"):
        simrun.run(GRAPH, 5, CFG, 5, tmp_path / "run", commands=[bad])
    assert not (tmp_path / "run").exists()  # refused before anything was written


def test_the_cli_runs_and_replays_a_run_on_a_generated_world(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fraktal import biomes, cli
    from fraktal.procedural import generate_world

    center = (32.55, 15.64)
    world = tmp_path / "w"
    generate_world(world, center, 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    commands = tmp_path / "in.jsonl"
    commands.write_text('{"tick": 30, "kind": "speed_factor", "car": "car-0002", "value": 0.0}\n')
    out, args = tmp_path / "run", ["--json"]
    where = ["--center", str(center[0]), str(center[1]), "--size-m", "800"]
    run_args = [
        "sim-run",
        str(world),
        *where,
        "--out",
        str(out),
        "--duration-s",
        "20",
        "--seed",
        "4",
    ]
    run_args += ["--cars-per-km", "20", "--people-per-km", "40", "--commands", str(commands), *args]
    assert cli.main(run_args) == cli.ExitCode.OK
    ran = json.loads(capsys.readouterr().out)["data"]
    assert ran["cars"] > 5 and ran["people"] > 5 and ran["ticks"] == 200
    assert ran["crossings"] > 0  # manila_quezon paints zebras
    assert cli.main(["sim-replay", str(world), str(out), *args]) == cli.ExitCode.OK
    assert json.loads(capsys.readouterr().out)["data"]["sim_sha256"] == ran["sim_sha256"]
    (out / "commands.jsonl").write_text("")
    assert cli.main(["sim-replay", str(world), str(out), *args]) == cli.ExitCode.FAILURE
    assert "changed after the run" in json.loads(capsys.readouterr().out)["error"]["message"]
