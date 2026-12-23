# Plan: live and offline simulation of mass multi-agent worlds (FRK-191)

Written 2026-12-23, planning only, no code. Awaiting Jian's review. Decisions are in
[ADR-0016](../adr/0016-one-python-simulation-core-stepped-and-streamed-to-viewers.md) (engine and
architecture) and [ADR-0017](../adr/0017-simulation-determinism-counter-based-randomness-and-a-decision-log.md)
(determinism and LLM replay). Cards FRK-184 and FRK-185 are folded in as slices 4 and 3.

## Where we are

- `fraktal.agents` builds a junction graph, then plans each car and person up front: a route, a speed
  profile, tracks on a fixed time grid (`SIM_DT` 0.1 s). `kernels/traffic.py` has car-following (IDM) and a
  crude junction rule. People walk on the verge and cross where a path meets a junction mouth.
- Nothing steps. A player, an LLM or a scenario event cannot change what an agent does next.
- Agents exist for the whole clip (no spawn or despawn), there are no groups, goals, roles or attributes,
  and the only output is `agents.json` / `people.json` / `drones.json`, which Godot replays in a 300 s loop
  and Blender bakes into frames (`tracks.json` with exact label-based boxes).
- All of that output shape is worth keeping: it is the contract with both renderers.

## 1. Scope and what the product is

**Recommendation: a mix with a fixed order. Dataset generator first, live sandbox second (same engine),
browser demo third (a thin client).**

- The money and the proof are in ADR-0011's first revenue line: custom data projects and sample datasets,
  here *labelled agent data* (tracks, attributes, events, behaviours) rendered by Blender. A buyer wants
  "500 pedestrians in a market, 5% jaywalking, with tracks and intent labels", which needs scenarios and a
  run log more than it needs a live window.
- The live sandbox is the same engine paced by the wall clock. It is the demo, the debugging tool and the
  place where LLM agents are tuned by eye. Per ADR-0012 it does not become a capture path.
- A browser version is a viewer on a hosted session. It matters for sales, not for data, so it comes after
  the engine is trustworthy.

**Layers, in build order** (each a plug-in to the same step, none a new engine):

| Layer | What it adds | Why this order |
|---|---|---|
| L0 Stepped traffic and people | A steppable world, crossings and waits, command and run logs | Everything else needs a loop that reacts |
| L1 Avatars and groups | Player or scripted avatars, groups with a leader and formation | Gives the live demo a point and tests commands |
| L2 Scenarios | A declarative spec: populations, events, metrics | The dataset product, and where "mass" is tested |
| L3 LLM agents | Perception, an action space, a bounded model broker | Needs L0-L2 to have something worth deciding |
| L4 Society and economy | Households, places, jobs, money, trip demand | Needs L3's agents and L2's scenarios; also makes traffic demand real |

Out of scope for this milestone: individual-level real population data (PLAN Q10), vehicles other than cars,
people and drones, combat or any harm modelling, multiplayer with more than one human, closed-loop robotics.

## 2. Where the simulation runs

**Recommendation: the Python/numba core, served over WebSocket. No GDScript port, no native extension yet.**

| Option | Verdict |
|---|---|
| GDScript port | No. Second implementation, no golden tests, cannot feed Blender, slow at 5k agents |
| Native extension in Godot | Not now. Ties the engine to a demo viewer; revisit via ADR-0005 if a profile says so |
| Python kernel over a socket | **Yes.** One implementation, testable headless, serves Godot and a browser |
| Hosted service | Same process on a server; only the deployment differs |

Shape: `fraktal.sim.World` holds struct-of-arrays state (position, heading, speed, kind, lane or path
progress, state flags, group id, role). `World.step(commands)` advances 0.1 s through kernels. A stepper owns
spawn and despawn. `fraktal sim run` is the offline driver (no pacing); `fraktal sim serve` is the live
driver: it steps at real time, sends a binary snapshot at 10 Hz (agent id, x, y, z, heading, speed, flags;
around 20 bytes an agent, 100 KB/s for 5,000 agents, delta-encoded later if needed), and accepts commands.
The viewer interpolates between snapshots, as it already does between track samples.

**Browser.** Godot 4 exports to the web and has `WebSocketPeer`, so the same client script should work in a
page against a hosted sim. Two unknowns to spike, not assume: Godot web export with the existing tile mesh
size and shaders, and per-session CPU on a hosted box. A fallback that needs no server is the existing
replay of a baked run. Hosting spend is a needs-human ask.

**Scale target:** 5,000 agents at real time on one core, 20,000 offline at 5x. The existing IDM kernel is
already array-shaped; neighbour search moves to a uniform grid (numba), which is the main new kernel.

## 3. Agent runtime

**Recommendation: rules drive every agent every tick; an LLM chooses *what to do next* for a few, never how
to steer.** Three tiers:

| Tier | Who | Decides | Cost |
|---|---|---|---|
| 0 Reflex | Everyone | Steering, braking, yielding, collision avoidance (IDM, a social-force-lite for walkers) | numba, free |
| 1 Planner | Everyone | Goal and route: where to go, when (schedule by role), which crossing; a seeded utility pick, no model | free |
| 2 Model | Avatars flagged `llm`, hero agents, and crowd agents hit by a trigger | A high-level action from a closed set, on a slow clock | bounded, below |

**Perception** is a function of the world, not a camera: for each model agent, a compact observation of
ego state (position on the road graph, speed, goal, current action), the next junction and its right of way,
the k nearest agents with relative bearing, distance, kind, speed, group and role (k about 8, within 30 m),
active scenario events in range, and a short memory summary the agent writes itself. Rendered to text with a
fixed template (stable for prompt caching).

**Actions** are a closed enum with typed parameters, validated before they touch state: `continue`,
`go_to(place)`, `wait(s)`, `follow(agent)`, `cross_at(crossing)`, `turn_at_next(left|right|straight)`,
`speed_pref(slow|normal|fast)`, `say(agent|group, text)` (stored, rendered as a bubble in Godot, no effect on
physics in v1), `join(group)`, `leave(group)`. Invalid or late output falls back to the current plan; the
event is logged. Tier 0 always keeps the agent from crashing whatever the model says.

**Cost bounds** (the numbers are the design; model prices are checked when money is spent):

- *Sim-time clock, not wall-clock.* A model agent decides when its timer (default every 5 to 10 sim-seconds
  for hero agents, 30 for crowd) fires, or on an event (blocked 5 s, crossing arrived, new agent in range, a
  scenario trigger, a message addressed to it). Between decisions it executes its plan.
- *Budget per run:* a cap on calls per sim-second and a total call and token ceiling in the scenario. A
  priority queue serves, in order: human-flagged avatars, event-triggered hero agents, timers, crowd. When
  the budget runs out the rest stay in tier 1. 100 hero agents at one decision per 10 s is 10 calls/s; a
  10-minute run is 6,000 calls, a number worth knowing before anyone pays for it.
- *Crowds are cheap.* Crowd agents use the small model (Haiku 5.5) and are batched: one call carries 20 to 30
  observations and returns a JSON array of actions. Hero agents use a stronger model (Sonnet 5.5).
- *Caching.* The system prompt and scenario text are a cached prefix. A decision cache keys on the quantised
  observation hash (offline runs only), so a thousand people at the same kerb with the same view cost one call.
- *Async.* A call in flight never blocks the step; the answer applies at `t + K` (ADR-0017).

First slices use a scripted mock model, so tests and demos cost nothing. Real calls begin only after Jian
approves spend.

## 4. Determinism

See ADR-0017. In short: one run key from `substream(seed, "sim")`, counter-based draws hashed from
`(key, agent id, tick, purpose)`, agents sorted by ID, one thread, tick-stamped commands in
`commands.jsonl`, and a `decisions.jsonl` that makes an LLM run replayable without a model. Replay must
reproduce `sim_sha256`; a checkpoint must resume to the same hash. A run with a different model is a new run.

## 5. Scenarios, societies and the economy

**A scenario** is a small versioned YAML file validated into a frozen dataclass, referenced by hash in the run:

```yaml
scenario: market_crossing_v1
world: {id: <world id>, tile: {center: [lon, lat], size_m: 500}}
duration_s: 600
populations:
  - {archetype: commuter_walker, count: 300, spawn: edge, schedule: day}
  - {archetype: driver, count: 80, spawn: edge}
groups:
  - {kind: family, size: [2, 5], share: 0.3, formation: follow_leader}
events:
  - {at_s: 120, kind: road_closure, edge: <id>, for_s: 180}
  - {when: "crowd_density > 1.5 @ crossing:c7", kind: spawn_group, ...}
avatars:
  - {id: player, kind: car, control: human}
  - {id: courier, kind: person, control: llm, goal: "deliver to the shop on the east side"}
llm_budget: {calls_per_s: 5, total_calls: 3000}
metrics: [mean_speed, queue_length_at_crossings, near_misses, trips_completed]
```

**Groups and roles.** A role is an archetype with a schedule template, a speed distribution and a place
preference (commuter, shopper, vendor, driver, guard). A group is members plus a leader plus a goal; members
steer to a formation offset behind or beside the leader, and the group moves at its slowest member's pace.
Groups form three ways, all seeded: spawned as a group, formed by a scenario event, or joined by an agent
action. Group ID and role go into the track attributes, so the data carries them as labels.

**Communities.** Places come from the world model: buildings already carry land use, so a place is a building
with a function (home, shop, workplace, school) assigned by a seeded rule over land use and size. A community
is a set of households that share a neighbourhood. No individual-level real data (PLAN Q10): everything is
synthetic.

**Economy, first version, small and testable.** Closed system, one currency, three things:

- *Households* (cash, a job) and *workplaces* (cash, wage, workers) and *shops* (cash, stock, price).
- A day loop per person: work, shop if needed, home. Wage moves cash from employer to worker; a purchase moves
  cash from household to shop and stock from shop to household; restocking moves cash from shop to a
  supplier node. Price rises as stock falls.
- *Trips are the economy's output*: each errand is an origin and destination for the traffic layer, so
  demand comes from behaviour, not from a count of cars per km.

Tests: total money is conserved to the cent; no negative stock or cash; same seed, same ledger hash; closing
a shop moves trips elsewhere; the metrics file reports trips, queue lengths and a Gini. Later bets, not now:
prices set by agents, credit, politics, institutions, LLM-negotiated trades.

## 6. Outputs

A run directory, content-addressed and listed in the dataset manifest (ADR-0003):

| File | Content |
|---|---|
| `run.json` | world id, seed, config, scenario hash, generator version, model IDs, `sim_sha256` |
| `states.parquet` | per agent per kept tick: id, kind, x, y, z, heading, speed, state, group, role, goal |
| `events.jsonl` | spawns, despawns, crossings, near-misses, yields, arrivals, transactions, scenario triggers |
| `commands.jsonl`, `decisions.jsonl` | the replay inputs (ADR-0017) |
| `metrics.json` | the scenario's metrics |
| `checkpoints/` | optional, for resume |

**Bake to renderers.** `fraktal sim bake RUN --fps N` samples the run at frame times and writes the existing
`agents.json`, `people.json` and `drones.json` shape, plus an `alive` mask for agents that spawn or despawn
(the current `Tracks` assume every agent exists for the whole clip) and the attributes above. Blender's
`render3d` then renders a run unchanged, and `tracks.json` gains role, group, intent and event labels next
to the exact label-image boxes. Godot loads the same baked files for replay and the socket for live.
Speech bubbles and group outlines are Godot-only extras.

## 7. Build slices

All additive until slice 5, so existing worlds and scene hashes do not move. Cards created on board 41.

| # | Slice | Card | Points | Acceptance test |
|---|---|---|---|---|
| 1 | Stepped world core: `fraktal.sim.World`, struct-of-arrays, counter-based RNG kernel, IDM and give-way as a step over the existing graph, uniform-grid neighbour search | new | 5 | Same seed twice gives the same `sim_sha256`; a stop-and-resume run gives it too; no car overlaps in a 5-minute 40-cars-per-km run; the hash kernel has a golden test; no Python loops over agents |
| 2 | Run directory, command log and replay: `fraktal sim run/replay`, `commands.jsonl`, checkpoints | new | 3 | A run with scripted commands replays to the same hash; a command stamped for tick *t* acts at *t*; a corrupt log fails loudly |
| 3 | Crossings and waits (FRK-185) | FRK-185 | 3 | People cross only at marked zebra crossings (asserted over a whole run); cars stop for a person on a crossing; queues form at a priority junction; no car-person overlap in a 5-minute run |
| 4 | Sim server and a Godot live client (FRK-184, split in two) | new + FRK-184 | 3 + 3 | Server: a headless test client connects, receives 10 Hz snapshots, sends a command, and the command is in the log. Client (manual check by Jian): drive a car, traffic brakes for it, a walker steps round it |
| 5 | Bake a run to the renderer files, with spawn and despawn | new | 3 | `bake` at frame times matches the run's positions to 1 mm; Blender renders a baked run and `tracks.json` has 0 mismatches against the label images (pod check) |
| 6 | Avatars and groups: avatar API, leader-follow formation, role and group attributes in tracks | new | 3 | A group of 5 reaches a goal together within a formation tolerance; group ID is in the baked tracks; a scripted avatar and a human avatar share one code path |
| 7 | Scenario spec and runner: YAML to frozen config, events, metrics, two example scenarios | new | 5 | A scenario file runs to a metrics file; a bad file is rejected with the offending key; the road-closure example shows longer queues than the same run without the closure |
| 8 | Perception and action API with a mock model: observations, closed action set, validation, fallback, `decisions.jsonl`, budget queue | new | 5 | With a scripted model: invalid actions fall back and are logged; the budget cap is never exceeded (sim-time fake clock); replay without the model matches `sim_sha256` |

Later cards (not created yet): real-model broker with batching and caching (needs-human: spend); economy v1
and places; browser spike (Godot web export, hosted session; needs-human: hosting); crowd behaviour in
dense squares; motorbikes and tuk-tuks as agent kinds; delta-encoded snapshots; a native core if profiling
asks.

## Risks

- **Procedural road networks are sparse and simple** (moving-agents-plan); mass behaviour needs dense
  squares, markets and junctions that the generators do not make yet. The scenario slice may need a
  hand-placed or generated test district.
- **LLM agent quality.** Models given a closed action set on a slow clock may look repetitive. Mitigation:
  keep tier 0 and 1 good enough that the crowd is believable without a model, and judge by looking.
- **Determinism cost.** Single-threaded, sorted iteration limits speed; the target scale is set with that in mind.
- **Scope.** "Society and economy" can swallow the project. The first economy is a conservation-law test
  harness plus trip demand, nothing more.
- **ADR-0006/0009.** Nothing here is proven to help a downstream model; per ADR-0009 we build for coverage and
  measure to steer. Agent data may be most useful for tracking and detection from the drone and street views,
  which needs its own benchmark before a claim.

## Questions for Jian

1. Is dataset-first, sandbox-second the right order, or should the live demo come before scenarios?
2. Approve the 5,000-agents-on-one-core bar as the trigger for a native core?
3. When may the first real LLM calls be paid for, and is there a monthly ceiling to design the budget around?
4. Do you want the hosted browser demo in this milestone or parked until the engine has a scenario or two?
