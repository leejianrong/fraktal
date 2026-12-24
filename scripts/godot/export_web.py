"""Export the Godot viewer for a browser, with one tile packed in (FRK-203).

    python scripts/godot/export_web.py SCENE_DIR OUT_DIR [--godot PATH]

SCENE_DIR is what ``fraktal scene`` wrote. The viewer project is copied to a staging directory with
the tile and the assets it uses, then exported with the Web template (no threads, so any static file
server will do: no COOP/COEP headers). OUT_DIR gets ``index.html`` and its files. Open it as
``index.html?live=ws://HOST:PORT`` with a ``fraktal sim-serve`` running. Needs the 4.x export
templates installed (``~/.local/share/godot/export_templates/<version>/``).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESET = """[preset.0]

name="Web"
platform="Web"
runnable=true
advanced_options=false
dedicated_server=false
custom_features=""
export_filter="all_resources"
include_filter="tile/*, assets/materials/*, assets/textures/*, shapes/*"
exclude_filter=""
export_path="{out}"
encryption_include_filters=""
encryption_exclude_filters=""
seed=0
encrypt_pck=false
encrypt_directory=false

[preset.0.options]

custom_template/debug=""
custom_template/release=""
variant/extensions_support=false
variant/thread_support=false
vram_texture_compression/for_desktop=true
vram_texture_compression/for_mobile=false
html/export_icon=true
html/custom_html_shell=""
html/head_include=""
html/canvas_resize_policy=2
html/focus_canvas_on_start=true
html/experimental_virtual_keyboard=false
progressive_web_app/enabled=false
"""


def _godot(given: str | None) -> str:
    found = given or shutil.which("godot")
    if not found:
        local = sorted((Path.home() / ".local/opt").glob("godot-*/Godot_v*linux.x86_64"))
        found = str(local[-1]) if local else None
    if not found:
        sys.exit("no Godot 4 binary: pass --godot PATH")
    return found


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("scene", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--godot")
    a = p.parse_args()
    godot = _godot(a.godot)
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fraktal-web-") as tmp:
        stage = Path(tmp) / "godot"
        shutil.copytree(ROOT / "godot", stage, ignore=shutil.ignore_patterns(".godot", "*.tmp"))
        shutil.copytree(a.scene, stage / "tile")
        for sub in ("materials", "textures"):
            shutil.copytree(ROOT / "assets" / sub, stage / "assets" / sub)
        (stage / "export_presets.cfg").write_text(
            PRESET.format(out=(a.out / "index.html").resolve())
        )
        for step in (["--import"], ["--export-release", "Web"]):
            run = subprocess.run(  # noqa: S603
                [godot, "--headless", "--path", str(stage), *step],
                capture_output=True, text=True, check=False, timeout=900,
            )  # fmt: skip
            if run.returncode != 0 or "SCRIPT ERROR" in run.stderr + run.stdout:
                sys.exit(f"godot {step[0]} failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}")
    size = sum(f.stat().st_size for f in a.out.iterdir()) / 1e6
    print(f"wrote {a.out / 'index.html'} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
