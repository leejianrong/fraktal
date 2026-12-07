"""Street ground textures from SDXL: asphalt, pavement and verge dust (FRK-140).

Usage: python sdxl_street.py OUT_DIR [--seeds 3] [--steps 20] [--size 1024]

Per role and seed writes ``OUT/<role>_<seed>.jpg`` (512 px, seamless through circular padding)
and its ``-normal`` and ``-rough`` maps from ``fraktal.pbr``, plus ``OUT/street.json`` with the
seam score and seconds. Generated images: nothing here reads real photographs. Runs locally on
the shared GPU through pueue (check nvidia-smi first), not on a pod.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fraktal import pbr  # noqa: E402  (numpy only; no bpy)

MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
STYLE = (
    "top-down flat orthographic photograph, even overcast lighting, seamless tileable texture, "
    "no objects"
)
ROLES = {
    "asphalt_worn": "worn grey asphalt road surface, visible aggregate, fine hairline cracks, "
    "faint tyre polish, dust in the pores",
    "asphalt_patched": "old grey asphalt with darker patched repairs and tar-filled cracks",
    "pavement_concrete": "weathered concrete pavement slab, stained, small chips, thin joints",
    "verge_dust": "dry dusty roadside ground, packed pale brown dirt with small gravel and "
    "a few sparse dry weeds",
}
NEGATIVE = (
    "text, letters, logo, watermark, people, objects, border, frame, perspective, vignette, "
    "road markings, lines, paint"
)


def circular(module: torch.nn.Module) -> None:
    for layer in module.modules():
        if isinstance(layer, torch.nn.Conv2d):
            layer.padding_mode = "circular"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--size", type=int, default=1024)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")
    circular(pipe.unet)
    circular(pipe.vae)
    print(f"loaded SDXL on {torch.cuda.get_device_name(0)}", flush=True)
    rows: list[dict[str, object]] = []
    for role, prompt in ROLES.items():
        for seed in range(a.seeds):
            t = time.time()
            gen = torch.Generator("cuda").manual_seed(seed)
            big = pipe(
                f"{prompt}, {STYLE}", negative_prompt=NEGATIVE, num_inference_steps=a.steps,
                height=a.size, width=a.size, generator=gen,
            ).images[0]  # fmt: skip
            img = big.resize((512, 512), Image.LANCZOS)
            name = f"{role}_{seed}"
            img.save(a.out / f"{name}.jpg", quality=92)
            rgb = np.asarray(img.convert("RGB"))
            normal, rough = pbr.derive(rgb, 4.0, 24.0, 0.8)
            Image.fromarray(normal).save(a.out / f"{name}-normal.jpg", quality=92)
            Image.fromarray(rough).save(a.out / f"{name}-rough.jpg", quality=92)
            rows.append({
                "name": name, "seconds": round(time.time() - t, 1),
                "seam": round(pbr.seam_score(rgb), 3),
            })  # fmt: skip
            print(f"{name} {rows[-1]['seconds']}s seam={rows[-1]['seam']}", flush=True)
    meta = {"model": MODEL, "steps": a.steps, "size": a.size, "style": STYLE, "rows": rows}
    (a.out / "street.json").write_text(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
