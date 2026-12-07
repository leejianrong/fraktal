# Plans: realism strips (FRK-129) and the milestone benchmark run (FRK-117, FRK-45)

Written 2026-12-03 as a proposal for Jian to edit. Nothing here has been run.

## FRK-129: realism strips, generated assets beside real chips

**Question it answers.** The realism gauge (`fraktal compare`) cannot tell whether a generated
asset (SDXL ground textures FRK-140, generated props, owned meshes) makes a render look less
fake. A person looking at matched pairs can.

**Design: paired ablation strips.** One fixed set of tiles per biome, same seed and camera, rendered
under four asset conditions, laid out one row per condition:

| Row | Textures | Props |
|---|---|---|
| A | procedural only | none |
| B | generated | none |
| C | procedural only | generated |
| D | generated | generated |

- Tiles: 2 per biome for the six overhead looks (arid, farmed plain, planned patchwork, dense
  tropical, informal, river plain), at 0.5 m, plus the eye-level strips for the three pilot cities.
- Beside every row: 3 real chips of the matching look (`data/eval`, evaluation only, never committed).
- Output: one contact sheet per biome under `data/review/assets/`, git-ignored, plus a one-line
  verdict per row written by Jian (better, same, worse) in a small table in this folder.
- Built as `scripts/refboard/asset_strips.py` on top of `look_sheet.py`, so it reuses the render path.
  A single flag set maps rows to settings, so the script needs no new renderer features.
- Cost: CPU only. About 4 rows x 8 tiles x ~1 minute at overhead, so under an hour per run.

**Done when:** sheets exist for each biome, Jian has marked each row, and the table records which
asset sets stay on by default.

**Open questions for Jian:** are the generated textures and props actually merged and usable now
(the card text is cut off, so I assumed so)? Should eye-level strips be part of this or a second pass?

## FRK-117 then FRK-45: the milestone run

### What we are measuring

ADR-0006 and ADR-0009 set the frame: building footprint segmentation, a fixed U-Net and recipe, and
only the data changes. Previous runs (V1 to V10) all missed the bar: synthetic pretraining sat
0.5 to 2.7 points below real-only at 1% real, with seed noise of about 3 points. Since then the
generator has changed a lot (Blender renderer, six overhead biomes, arid relief, water, planned
suburbs, farmed plains, highways, car parks), so the question for this run is:

> Does pretraining on the new biome pack beat real-only at scarce real data, in the tropics, and
> which biomes carry the gain?

### Step 0, FRK-117 (local, no GPU, about 2 hours)

1. Per-band stretch in `chips.py` (the global stretch gives the green cast; ADR-0012 addendum).
2. Refit `palette.json` from the new train chips (train tiles only, never test).
3. Drop `KHARTOUM_TONE` as the default tone.
4. Rebuild chips and re-run the **real-only** arms (arm 1 at 1%, arm 2 at 100%) on CPU or a short pod
   job. These are the new baselines.
5. Write down old and new colour distances to Maxar and Open Cities (`fraktal compare`).

Gate: if the new real-only numbers differ from the old by more than seed noise, record them as the
baseline. Do not compare new synthetic results against old baselines.

### Step 1, FRK-45 (pod)

**Data.**
- Synthetic: the biome pack rendered through the overhead path (Blender where affordable, the 2.5D
  path for volume), at least 20 worlds per biome so each biome has a few hundred chips at the
  benchmark GSD. All with held-out footprints excluded (no benchmark leakage, ADR-0006).
- Real: SpaceNet 2 Khartoum chips (rebuilt in step 0) for training, fine-tuning and the existing
  test split. Open Cities AI (ODbL-1.0, 90 chips in `data/eval/open-cities-10`) is the **tropical
  test set only**: Jian's 2026-11-04 decision is private evaluation, no training, aggregate scores
  only. So the tropical number is zero-shot transfer: models pretrained on the pack and fine-tuned
  on Khartoum 1%, scored on Open Cities. 90 chips is small, so report the spread and read gaps
  under about 3 points as noise.
- Chip mix (Jian, 2026-12-06): 2.5D for most chips, Blender for a fixed 10 to 15% subset. Report
  both shares and, if affordable, one arm per render path.

**Arms** (same U-Net, 3000 steps, seeds 0, 1, 2, same real subset per seed):

| Arm | Pretrain | Fine-tune | Purpose |
|---|---|---|---|
| 1 | none | 1% real | floor |
| 2 | none | 100% real | ceiling |
| 3a | whole biome pack | 1% real | headline |
| 3b..3g | one biome each | 1% real | which biome carries the gain |
| 3h | whole pack minus one biome (leave-one-out) | 1% real | does the pack complement itself |
| 4 | previous best variant (v8 or v9) | 1% real | control: new pack against the old one |

Also record synthetic-only IoU on real tiles per biome, as the zero-shot gauge (V1: 0, v6: about 0.3).

**Metrics.** Pixel IoU on the held-out test tiles: overall, then per biome-of-origin for the real
tropical tiles where a look can be assigned (dense, informal, farmland, coast). Report mean and
spread over seeds. Success is not gated (ADR-0009), but the earlier bar stays as the reference:
arm 3a at least 5 points above arm 1 and at least 90% of arm 2. Read a difference under about
3 points as noise, as in the 1% run.

**Run mechanics** (`docs/RUNPOD.md`, `runpod-jobs` skill).
- Pod: A40 or similar, `RP_MAX_HOURLY_USD` and `RP_MAX_LIFETIME_SECS` set, dead-man's-switch on.
- Rendering on the pod CPU in the background while the GPU trains, as `ablation.sh` does.
  Rough budget: 3 minutes per arm x about 12 arms x 3 seeds is about 2 hours of GPU, a few dollars
  (the 1% ablation cost about $1.10). Rendering on the pod CPU is the open part of the cost.
  **Hard cap: $10** (Jian, 2026-12-06): `RP_MAX_HOURLY_USD` and `RP_MAX_LIFETIME_SECS` are set so the
  pod cannot exceed it, and the arm list is cut (fewer per-biome arms, then fewer seeds) rather than
  the cap raised. Ask before going over.
- Progress via `fraktal-log` lines and `scripts/runpod/status.sh`; the report is printed between
  `RP_REPORT_BEGIN` and `RP_REPORT_END` so a failed relay does not lose it.
- Teardown confirmed with `runpodctl pod list`.

**Outputs.** A result section in ADR-0006 (whatever the result), a per-biome table, and the
leftover board work it implies (for example, "arid look carries the gain, so build more arid
variety"). Pod terminated is a done-when item.

### FRK-45 scoped (2026-12-07, for Jian's go)

**Real-only arms are not re-run.** Arms 1 and 2 were measured in step 0 on the same chips, 3 seeds:
1% real 0.517, 100% real 0.642. The pod only trains the pretrain arms.

**Biomes in the pack (6):** dense_urban, informal_settlement, planned_patchwork, arid_badlands,
farmed_plain, river_plain. These are the six overhead looks above, one preset each.

**Chips.** `fraktal synth --procedural --biome <b> --regions 20 --max-chips 16`, neutral tone,
palette refit on the new train chips, held-out footprints excluded. Measured locally: one region
takes 29 s and gives about 16 chips (4 dropped), so 20 regions per biome is about 10 minutes and
about 320 chips. Six biomes is about an hour on this CPU, about 1,900 chips. **Render locally, ship
a tarball**: pod CPUs are slow and billed by the hour, and render time is not a GPU cost.

**Arms on the pod** (3 seeds, 3000 steps, pretrain then 1% fine-tune):

| Arm | Pretrain on | Count |
|---|---|---|
| 3a | all six biomes together | 1 |
| 3b..3g | one biome each | 6 |
| 3h | all minus one (leave-one-out), run for the two biomes that look best alone | 2 |
| 4 | previous best variant (v9 wide randomised), re-rendered on the new chips | 1 |

That is 10 arms x 3 seeds = 30 runs at about 4 minutes (pretrain plus fine-tune) = about 2 hours
on an A40. At the rate of the last ablation (about $0.50 an hour) that is **about $1 to $2 with
margin**, far under the $10 cap. Set `RP_MAX_LIFETIME_SECS` to 4 hours and `RP_MAX_HOURLY_USD` to
$1.50: a hard ceiling of $6.

**Tropical test.** After each arm, score the Khartoum-fine-tuned model on the 90 Open Cities chips
(zero-shot, aggregate IoU only, no chips copied to the pod: the chips stay local, so this part runs
**locally** from the returned checkpoints; the pod must return one checkpoint per run).

**Two gaps in the code to close first** (each a small PR before launch):
1. `fraktal ablate` takes ablation variants, not biome sets. It needs a `--sets name=dir[,dir...]`
   option so an arm can pretrain on one directory or a union, plus checkpoint saving per run.
2. **The Blender share does not exist yet.** `fraktal synth` is the 2.5D path only. The Blender
   overhead renders (`look_sheet.py`) produce `sensor.png` and labels per tile, not benchmark chips
   with the split filter. Bridging them is a real piece of work (a tiling and labelling step and the
   held-out exclusion), and Blender is slow on CPU. Recommendation: run the 2.5D arms now, report
   the 2.5D share as 100%, and make the Blender bridge its own card; add one Blender arm (3i, 10 to
   15% of chips) in a second, cheaper run. This departs from the 2026-12-06 split, so it needs a yes.

### Risks
- At 1% real, seed noise is about 3 points, so per-biome arms may not separate. Mitigation: 3 seeds
  minimum, and report the leave-one-out arm as the sturdier signal.
- Eval is on Khartoum and tropical sets while several biomes (suburbs, farmed plain) look nothing like
  them. Those arms may show no gain by design: the run measures coverage, not just realism.
- The Blender render on a pod CPU is slow. Decide up front how many chips come from Blender and how
  many from the 2.5D path, and record the split, since it is a confound.

### What I need from Jian before step 1
1. ~~Pod spend~~ settled: $10 hard cap. Launch still waits on 2 and 3.
2. ~~Open Cities~~ settled as the test set only (licence ODbL-1.0 checked; see Data above).
3. ~~Blender versus 2.5D~~ settled: 2.5D for volume, Blender for 10 to 15%.
