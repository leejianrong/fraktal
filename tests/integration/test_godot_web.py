"""The viewer runs in a browser: a Godot web export draws a live `sim-serve`, a command round-trips.

FRK-203. Needs a Godot 4 binary with the Web export templates installed, node with playwright-core
(PLAYWRIGHT_CORE=/path/to/playwright-core/index.mjs) and a Playwright Firefox; skipped otherwise.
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

ROOT = Path(__file__).resolve().parents[2]


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_a_browser_draws_a_live_session_and_a_command_round_trips(tmp_path: Path) -> None:
    core = os.environ.get("PLAYWRIGHT_CORE")
    templates = list(
        (Path.home() / ".local/share/godot/export_templates").glob("*/web_nothreads_release.zip")
    )
    godot = (
        os.environ.get("FRAKTAL_GODOT")
        or shutil.which("godot")
        or next(
            iter(sorted((Path.home() / ".local/opt").glob("godot-*/Godot_v*linux.x86_64"))), None
        )
    )
    if not (core and Path(core).exists() and shutil.which("node") and templates and godot):
        pytest.skip("needs Godot with Web templates, node and PLAYWRIGHT_CORE")
    world, scene, site, run = (
        tmp_path / "w",
        tmp_path / "scene",
        tmp_path / "site",
        tmp_path / "run",
    )
    generate_world(world, (104.0, 1.5), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    assert main(["scene", str(world), "--out", str(scene), "--size-m", "400"]) == 0
    export = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts/godot/export_web.py"), str(scene), str(site),
         "--godot", str(godot)],
        capture_output=True, text=True, timeout=900, check=False,
    )  # fmt: skip
    assert export.returncode == 0, export.stdout + export.stderr
    ws, http = _port(), _port()
    serve = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "fraktal", "sim-serve", str(world), "--size-m", "400", "--out",
         str(run), "--duration-s", "600", "--cars-per-km", "25", "--people-per-km", "40",
         "--port", str(ws)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    files = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "http.server", str(http), "--bind", "127.0.0.1",
         "--directory", str(site)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        time.sleep(6)  # the server builds its world before it listens
        probe = subprocess.run(  # noqa: S603
            ["node", str(ROOT / "scripts/godot/web_probe.mjs"), "firefox",
             f"http://127.0.0.1:{http}/index.html?live=ws://127.0.0.1:{ws}"],
            capture_output=True, text=True, timeout=240, check=False,
        )  # fmt: skip
    finally:
        serve.terminate()
        files.terminate()
        serve.wait(timeout=30)
        files.wait(timeout=30)
    assert probe.returncode == 0, probe.stdout + probe.stderr
    report = json.loads(probe.stdout.strip().splitlines()[-1])
    assert report["ok"] and report["status"]["acks"] > 0 and report["status"]["errors"] == []
    kinds = {json.loads(x)["kind"] for x in (run / "commands.jsonl").read_text().splitlines()}
    assert "avatar" in kinds  # the browser's avatar reached the sim and is in its command log
