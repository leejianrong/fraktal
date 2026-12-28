# heroes_semula: a recorded model-agents session

Recorded 2026-12-28 for `scenarios/heroes_semula.yaml` by a Haiku subagent answering semula's parked
calls (no paid API). 24 decisions for four walkers, none refused.

- `decisions.jsonl`: every decision of the run (tick, walker, observation hash, the model's raw answer,
  the action applied). The run it came from has `sim_sha256`
  `46c2265b15d0289e789adc6fb543f1c3e7a87cdbfeb2f60a185248a183fa427d`.
- `semula/`: the semula project export (6 entries, one per batched call), for `semula import`.

The world: `fraktal generate --fallback procedural --center 104.0 1.5 --biome manila_quezon
--size-m 1200 --seed 3 --out WORLD`.

Replay with no agent (semula in replay mode, project `fraktal`):

```bash
cd ~/projects/abang-ai/semula && SEMULA_MODE=replay SEMULA_PORT=18081 uv run semula serve &
SEMULA_URL=http://127.0.0.1:18081 uv run semula import scenarios/recordings/heroes_semula/semula
SEMULA_URL=http://127.0.0.1:18081 uv run fraktal sim-scenario WORLD scenarios/heroes_semula.yaml --out RUN
```

The hash equals the one above on the machine that recorded it. CI's machine produced a different
one for the same scenario (see the plan doc), so treat the hash as a within-machine check; the
`decisions.jsonl` actions are what carry over. (Checked on the day: record, then replay with the project in replay
mode, gave the same hash and a byte-identical `decisions.jsonl`.)
