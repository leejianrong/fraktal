"""FRK-107 before/after: a biome rendered without and with industrial sites, beside real SN7 cells.

EVALUATION AND LOOKING ONLY (real tiles, ADR-0008): the sheet goes under data/, never committed.
One row per biome: OURS without sites | OURS with sites | real SN7 cells.
Needs `FRAKTAL_BPY_PYTHON`.

Usage: uv run python scripts/refboard/industrial_strip.py \
           --sn7 data/eval/spacenet-regions/sn7 --work data/scratch/industrial \
           --sheet data/review/regions/industrial.jpg
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from fraktal import biomes
from fraktal.industrial import IndustrialConfig
from fraktal.procedural import generate_world

sys.path.insert(0, str(Path(__file__).parent))
import subprocess  # noqa: E402

from look_sheet import GSD_M, SIZE_M, TILE  # noqa: E402
from pull_spacenet_regions import to_image  # noqa: E402

# (biome, centre, SN7 cells with big halls)
ROWS = [
    ("farmed_plain", (-1.5, 52.0), (53, 54, 57)),
    ("dense_urban", (-0.1, 51.5), (51, 52)),
]


def render(biome: str, centre: tuple[float, float], work: Path, seed: int, on: bool) -> Image.Image:
    tag = f"{biome}-{seed}-{'on' if on else 'off'}"
    world, out = work / tag, work / f"{tag}-img"
    cfg = biomes.resolve(biome)
    if not on:
        cfg = dataclasses.replace(cfg, industrial=IndustrialConfig())
    generate_world(world, centre, seed, cfg)
    cmd = [
        "uv", "run", "fraktal", "render3d", str(world), "--out", str(out),
        "--center", str(centre[0]), str(centre[1]), "--size-m", str(SIZE_M),
        "--gsd-m", str(GSD_M), "--samples", "16", "--device", "cpu",
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)
    return Image.open(out / "image.png").convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sn7", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--sheet", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    for p in (a.work, a.sheet):
        if "data" not in p.resolve().parts:
            sys.exit(f"{p} must be inside data/ (git-ignored): the sheet holds real tiles")
    a.work.mkdir(parents=True, exist_ok=True)
    a.sheet.parent.mkdir(parents=True, exist_ok=True)
    cells = sorted(a.sn7.glob("*.tif"))
    cols = 2 + max(len(r[2]) for r in ROWS)
    sheet = Image.new("RGB", (TILE * cols, (TILE + 16) * len(ROWS)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (biome, centre, picks) in enumerate(ROWS):
        y = r * (TILE + 16)
        for c, on in enumerate((False, True)):
            img = render(biome, centre, a.work, a.seed, on).resize((TILE, TILE))
            sheet.paste(img, (c * TILE, y))
            draw.text(
                (c * TILE + 3, y + TILE + 2), f"{biome} {'AFTER' if on else 'BEFORE'}", fill="black"
            )
        for c, cell in enumerate(picks, 2):
            img, _ = to_image(cells[cell])
            sheet.paste(img.resize((TILE, TILE)), (c * TILE, y))
            draw.text((c * TILE + 3, y + TILE + 2), f"SN7 cell {cell:02d}", fill="black")
    sheet.save(a.sheet, quality=88)
    print(f"wrote {a.sheet}", file=sys.stderr)


if __name__ == "__main__":
    main()
