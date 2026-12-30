# heroes_semula: a recorded model-agents session

Recorded 2026-12-28 for `scenarios/heroes_semula.yaml` by a Haiku subagent answering semula's parked
calls (no paid API). 24 decisions for four walkers, none refused.

- `decisions.jsonl`: every decision of the run (tick, walker, observation hash, the model's raw answer,
  the action applied). Played back, the run has `sim_sha256`
  `df8bfb09a17419faa7d5dda00da4d1309090fb0454cf62006cb257805efd898e`
  on any machine (the recording-day hash, `46c2265b...`, predates FRK-209's exact `hypot`/`atan2`;
  the decisions are unchanged).
- `semula/`: the semula project export (6 entries, one per batched call), for `semula import`.

The world: `fraktal generate --fallback procedural --center 104.0 1.5 --biome manila_quezon
--size-m 1200 --seed 3 --out WORLD`.

Replay with no agent (semula in replay mode, project `fraktal`):

```bash
cd ~/projects/abang-ai/semula && SEMULA_MODE=replay SEMULA_PORT=18081 uv run semula serve &
SEMULA_URL=http://127.0.0.1:18081 uv run semula import scenarios/recordings/heroes_semula/semula
SEMULA_URL=http://127.0.0.1:18081 uv run fraktal sim-scenario WORLD scenarios/heroes_semula.yaml --out RUN
```

The hash equals the one above on every machine; the test `test_recorded_scenario.py` asserts it on CI.
(Checked on the day: record, then replay with the project in replay mode, gave the same hash and a
byte-identical `decisions.jsonl`.)
