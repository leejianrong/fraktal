"""The Godot viewer follows a live `sim-serve` session and drives an avatar in it (FRK-184).

Needs a Godot 4 binary (see test_godot_viewer.py); skipped otherwise. Runs headless.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from fraktal import biomes
from fraktal.cli import main
from fraktal.procedural import generate_world

pytestmark = pytest.mark.integration

PROJECT = Path(__file__).resolve().parents[2] / "godot"


def _godot() -> str | None:
    found = os.environ.get("FRAKTAL_GODOT") or shutil.which("godot")
    if found:
        return found
    local = sorted((Path.home() / ".local/opt").glob("godot-*/Godot_v*linux.x86_64"))
    return str(local[-1]) if local else None


def _fraktal(*args: str) -> list[str]:
    return [sys.executable, "-m", "fraktal", *args]


def test_the_viewer_draws_a_live_session_and_its_avatar_replays(tmp_path: Path) -> None:
    godot = _godot()
    if godot is None:
        pytest.skip("no Godot 4 binary (set FRAKTAL_GODOT)")
    world, scene, out = tmp_path / "w", tmp_path / "scene", tmp_path / "run"
    generate_world(world, (104.0, 1.5), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    assert main(["scene", str(world), "--out", str(scene), "--size-m", "400"]) == 0
    subprocess.run([godot, "--headless", "--path", str(PROJECT), "--import"],
                   capture_output=True, timeout=300, check=False)  # fmt: skip
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen(  # noqa: S603
        _fraktal("sim-serve", str(world), "--size-m", "400", "--out", str(out),
                 "--duration-s", "40", "--cars-per-km", "25", "--people-per-km", "40",
                 "--port", str(port), "--tick-s", "0.02", "--json"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        time.sleep(3)  # the server builds the world before it listens; the viewer retries nothing
        viewer = subprocess.run(  # noqa: S603
            [godot, "--headless", "--path", str(PROJECT), "--", "--scene", str(scene),
             "--live", f"ws://127.0.0.1:{port}", "--live-selftest"],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        result, err = server.communicate(timeout=90)
    finally:
        server.kill()
    out_text = viewer.stdout + viewer.stderr
    assert viewer.returncode == 0, out_text
    assert "SCRIPT ERROR" not in out_text, out_text
    assert "LIVE frames" in viewer.stdout and "errors []" in viewer.stdout
    kinds = [json.loads(x)["kind"] for x in (out / "commands.jsonl").read_text().splitlines()]
    assert kinds and set(kinds) == {"avatar", "avatar_off"} and kinds[-1] == "avatar_off", err
    hash_ = json.loads(result)["data"]["sim_sha256"]
    replay = subprocess.run(  # noqa: S603
        _fraktal("sim-replay", str(world), str(out), "--json"),
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["data"]["sim_sha256"] == hash_
