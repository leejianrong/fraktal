"""Baking a run to renderer track files (FRK-198)."""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from fraktal import agents, markings, sim, simrun

BOUNDS = (0.0, 0.0, 600.0, 500.0)
STREET = gpd.GeoDataFrame(
    {"road_class": ["arterial", "local"], "width_m": [12.0, 6.0], "bridge": [0.0] * 2},
    geometry=[LineString([(0, 250), (600, 250)]), LineString([(300, 0), (300, 250)])],
)
GRAPH = agents.build_graph(STREET, BOUNDS)
ZEBRA = markings.Zebra(300.0, 250.0, 1.0, 0.0, 12.0, "arterial")
CONFIG = sim.SimConfig(
    traffic=agents.TrafficConfig(cars_per_km=25.0), people_per_km=30.0, duration_s=30.0
)
COMMANDS = [
    simrun.Command(20, "avatar", simrun.AVATAR, pose=(120.0, 247.0, 0.0, 6.0)),
    simrun.Command(120, "speed_factor", "car-0001", 0.2),
]


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    # keep_every 7 on purpose: the bake does not depend on which states were saved
    simrun.run(GRAPH, 5, CONFIG, 300, out, commands=COMMANDS, crossings=[ZEBRA], keep_every=7)
    return out


def _states(out: Path) -> list[dict[str, dict[str, np.ndarray]]]:
    """Every tick's cars and people, by stepping the run's own world again."""
    world = sim.World(GRAPH, 5, CONFIG, [ZEBRA])
    by_tick = {c.tick: [c] for c in COMMANDS}
    states = []
    for _ in range(301):
        states.append({"cars": world.snapshot(), "people": world.people_snapshot()})
        if world.tick < 300:
            simrun._apply(world, by_tick)
            world.step()
    return states


def test_a_bake_at_the_tick_rate_is_every_tick_of_the_run_to_a_millimetre(run_dir: Path) -> None:
    cars, people = simrun.bake(GRAPH, run_dir, 10.0, [ZEBRA])
    truth = _states(run_dir)
    assert cars.x.shape == (len(cars.ids), 301) and people.x.shape == (len(people.ids), 301)
    assert np.allclose(cars.t, np.arange(301) / 10.0)
    for k in (0, 1, 17, 150, 300):
        for field in ("x", "y", "heading", "speed"):
            assert np.abs(getattr(cars, field)[:, k] - truth[k]["cars"][field]).max() < 1e-9
            assert np.abs(getattr(people, field)[:, k] - truth[k]["people"][field]).max() < 1e-9
    rounded = np.array(cars.as_dict()["x"])  # the file keeps millimetres
    assert np.abs(rounded - cars.x).max() <= 5e-4
    assert cars.kind == "car" and people.kind == "person" and cars.ids[0] == "car-0000"


def test_a_bake_at_another_rate_hits_the_ticks_and_blends_between_them(run_dir: Path) -> None:
    cars, _ = simrun.bake(GRAPH, run_dir, 30.0, [ZEBRA])
    truth = _states(run_dir)
    assert cars.x.shape[1] == 901
    for k in range(0, 901, 3):  # every third frame is a tick
        assert np.abs(cars.x[:, k] - truth[k // 3]["cars"]["x"]).max() < 1e-9
    a, b = truth[40]["cars"], truth[41]["cars"]
    for step in (1, 2):  # a third and two thirds of the way through tick 40 to 41
        want = a["x"] + (b["x"] - a["x"]) * step / 3.0
        assert np.abs(cars.x[:, 120 + step] - want).max() < 1e-9
    turn = (b["heading"] - a["heading"] + np.pi) % (2 * np.pi) - np.pi
    assert np.abs(cars.heading[:, 121] - (a["heading"] + turn / 3.0)).max() < 1e-9


def test_a_window_starts_at_zero_and_matches_the_run_at_that_time(run_dir: Path) -> None:
    cars, people = simrun.bake(GRAPH, run_dir, 10.0, [ZEBRA], start_s=5.0, duration_s=4.0)
    truth = _states(run_dir)
    assert cars.x.shape[1] == 41 and cars.t[0] == 0.0 and cars.t[-1] == pytest.approx(4.0)
    assert np.abs(cars.x[:, 0] - truth[50]["cars"]["x"]).max() < 1e-9
    assert np.abs(people.y[:, 40] - truth[90]["people"]["y"]).max() < 1e-9


def test_a_bad_request_or_an_altered_run_is_refused(run_dir: Path, tmp_path: Path) -> None:
    for kwargs, message in (
        ({"fps": 0.0}, "fps"),
        ({"fps": 10.0, "start_s": 99.0}, "outside the run"),
        ({"fps": 10.0, "duration_s": 0.01}, "fewer than two frames"),
    ):
        with pytest.raises(simrun.RunError, match=message):
            simrun.bake(GRAPH, run_dir, crossings=[ZEBRA], **kwargs)
    with pytest.raises(simrun.RunError, match="crossings differ"):
        simrun.bake(GRAPH, run_dir, 10.0)
    copy = tmp_path / "copy"
    copy.mkdir()
    for f in run_dir.iterdir():
        if f.is_file():
            (copy / f.name).write_bytes(f.read_bytes())
    (copy / "commands.jsonl").write_text("")
    with pytest.raises(simrun.RunError, match="changed after the run"):
        simrun.bake(GRAPH, copy, 10.0, [ZEBRA])


def test_the_cli_writes_the_track_files_the_renderers_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fraktal import biomes, cli
    from fraktal.procedural import generate_world

    world, run, out = tmp_path / "w", tmp_path / "run", tmp_path / "tracks"
    generate_world(world, (32.55, 15.64), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    base = ["--size-m", "800", "--seed", "4", "--json"]
    sim_run = ["sim-run", str(world), "--out", str(run), "--duration-s", "10", *base]
    assert cli.main([*sim_run, "--cars-per-km", "20", "--people-per-km", "30"]) == cli.ExitCode.OK
    capsys.readouterr()
    bake = ["sim-bake", str(world), str(run), "--out", str(out), "--fps", "5", "--json"]
    assert cli.main([*bake, "--car-style", "mesh"]) == cli.ExitCode.OK
    info = json.loads(capsys.readouterr().out)["data"]
    assert info["frames"] == 51 and info["files"] == ["agents.json", "people.json"]
    car_file = json.loads((out / "agents.json").read_text())
    assert car_file["car_style"] == "mesh" and car_file["kind"] == "car"
    assert len(car_file["ids"]) == info["cars"] == len(car_file["x"])
    assert len(car_file["x"][0]) == len(car_file["t"]) == len(car_file["heading"][0]) == 51
    assert car_file["t"][:3] == [0.0, 0.2, 0.4]
    assert json.loads((out / "people.json").read_text())["kind"] == "person"
    assert cli.main([*bake[:-1], "--fps", "0", "--json"]) == cli.ExitCode.FAILURE


def test_baked_files_load_back_as_tracks_and_wrong_frame_times_are_refused(
    run_dir: Path, tmp_path: Path
) -> None:
    cars, people = simrun.bake(GRAPH, run_dir, 10.0, [ZEBRA], duration_s=2.0)
    (tmp_path / "agents.json").write_text(json.dumps({**cars.as_dict(), "car_style": "mesh"}))
    (tmp_path / "people.json").write_text(json.dumps(people.as_dict()))
    got, walkers, style = agents.load_baked(tmp_path, np.arange(5) / 10.0)  # fewer frames: cropped
    assert style == "mesh" and got.x.shape == (len(cars.ids), 5) and walkers is not None
    assert np.abs(got.x - cars.x[:, :5]).max() < 5e-4 and walkers.kind == "person"
    for times, message in ((np.arange(5) / 8.0, "bake with"), (np.arange(40) / 10.0, "bake with")):
        with pytest.raises(ValueError, match=message):
            agents.load_baked(tmp_path, times)
    with pytest.raises(ValueError, match="no agents.json"):
        agents.load_baked(tmp_path / "empty", [0.0])
