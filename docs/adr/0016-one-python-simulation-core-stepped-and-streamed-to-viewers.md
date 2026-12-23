# ADR-0016: One Python simulation core, stepped and streamed to viewers; the live sandbox and the dataset generator are the same engine

- Status: Proposed (2026-12-23, awaiting Jian's review)
- Date: 2026-12-23
- Deciders: Jian
- Plan: [docs/research/multi-agent-simulation-plan.md](../research/multi-agent-simulation-plan.md)

## Context

The vision (FRK-191) is live and offline simulation of mass multi-agent worlds: NPCs, avatars driven by
a person or an LLM, groups, scenarios, communities and an economy. Today `fraktal.agents` plans each
agent's whole path up front and writes tracks on a fixed time grid; the Godot viewer replays a 300 s loop
(FRK-184 and FRK-185 are the first asks to make it live and to make crossings and waits real).
That design cannot react to a player, an LLM decision or a scenario event, because nothing steps.

ADR-0011 makes the studio the product, with datasets first. ADR-0012 makes Blender the product renderer
and Godot a light demo viewer. ADR-0005 keeps kernels array-in, array-out, with a seam for a later native
core. ADR-0003 makes a run a function of its inputs.

## Decision

1. **One engine, two uses.** A stepped simulation (`fraktal.sim`, kernels in `kernels/`) is the only place
   agent behaviour lives. Offline it runs flat out and writes a run directory; live it runs at wall-clock
   pace and streams state. Same code, same seed, same result. The dataset generator comes first and pays
   the bills; the live sandbox is the same engine behind a socket, and the browser demo is a thin client.
2. **The core stays Python (numpy and numba) behind the ADR-0005 seam.** State is struct-of-arrays, one
   fixed step (`dt = 0.1 s`, as `SIM_DT` today), kernels take arrays and return arrays. A Rust core is
   revisited when a profile shows the step, not the LLM, dominates at the target scale (5,000 agents at
   real time on one core is the bar).
3. **No GDScript port.** A second implementation would drift from the first and break the determinism
   contract (ADR-0003) and the golden tests. Godot, and later a browser, are viewers: they render snapshots
   and send commands.
4. **A sim service speaks WebSocket.** `fraktal sim serve` runs one session per process and sends binary
   snapshots at 10 Hz with the client interpolating; clients send commands (a player's controls, a spawn,
   a scenario trigger). Godot has `WebSocketPeer` on desktop and web, so the same client works in both.
   Local play is localhost; a hosted demo is the same process on a small CPU box.
5. **Blender renders baked runs.** A run is baked to the existing `Tracks` and `tracks.json` shape (with
   spawn and despawn added), so the product renderer needs no live connection and every run is replayable.
6. **Layers come in order:** stepped traffic and people with crossings; avatars and groups; scenarios;
   LLM-driven agents; economy and communities. Each layer is a plug-in to the same step, not a new engine.

## Alternatives considered

| Option | Why not |
|--------|---------|
| Port the traffic kernel to GDScript | Two codebases, no golden tests, slow at scale, cannot serve Blender runs or a browser |
| Godot native extension (C++ or Rust GDExtension) now | Pays the native cost before a profile asks for it; ties the engine to Godot, which ADR-0012 calls a demo viewer |
| Simulate inside Blender | Blender is offline and per-frame; no live loop |
| Rewrite in Rust now | ADR-0005 chose Python first; the unknowns are behaviour and LLM cost, not step speed |
| Replay-only demo (status quo) | Cannot react to a player, an LLM or a scenario |

## Consequences

- `simulate_cars` and `simulate_people` become thin offline drivers over the stepper, in a later slice, once
  the stepper reproduces them closely enough. Until then the old path stays and existing scene hashes do not move.
- The hosted browser demo costs CPU per session, so it needs a concurrency cap; spending on hosting is a
  needs-human decision (workspace rules).
- Network latency makes a remote player's car feel laggy; the first answer is client-side smoothing, not
  prediction. A demo, not a driving simulator.
