"""A copy of assets/ without the generated textures (FRK-129), for with-and-without strips.

The ground detail files (gen-soil-red, gen-asphalt-worn) are deleted, so the ground shader skips
them, and the four building materials that use a generated texture (cracked concrete, cracked
plaster, peeling paint, clay tile) take the spec of a plain sibling. Point FRAKTAL_ASSETS at the
copy for the "without" arm. Usage: python plain_assets.py OUT_DIR  (inside data/, git-ignored)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAIN_SIBLING = {
    "wall-concrete-cracked": "wall-concrete",
    "wall-plaster-cracked": "wall-plaster-pale",
    "wall-paint-peeling": "wall-plaster-sand",
    "roof-tile-clay": "roof-tile",
}


def main() -> int:
    out = Path(sys.argv[1])
    if "data" not in out.resolve().parts:
        sys.exit(f"{out} must be inside data/ (git-ignored)")
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "assets", out)
    for gen in (out / "textures").glob("gen-*"):
        gen.unlink()
    for name, plain in PLAIN_SIBLING.items():
        text = (
            (out / "materials" / f"{plain}.json").read_text().replace(f'"{plain}"', f'"{name}"', 1)
        )
        (out / "materials" / f"{name}.json").write_text(text)
    print(f"plain assets in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
