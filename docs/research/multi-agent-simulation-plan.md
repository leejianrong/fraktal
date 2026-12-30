# Plan: live and offline simulation of mass multi-agent worlds (FRK-191)

Written 2026-12-23, planning only, no code. Jian answered the four review questions the same day (see
"Decisions" at the end); he accepted both ADRs the same day. Decisions are in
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

**Browser (in this milestone, Jian 2026-12-23).** Godot 4 exports to the web and has `WebSocketPeer`, so the same client script should work in a
page against a hosted sim. Two unknowns to spike, not assume: Godot web export with the existing tile mesh
size and shaders, and per-session CPU on a hosted box. A fallback that needs no server is the existing
replay of a baked run. Hosting spend is a needs-human ask. A hosted session runs scripted NPCs and recorded model answers only,
never a live model (section 3).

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

**Model backend: no paid API.** Jian's direction is Haiku subagents, semula and scripted NPCs, in that
order of preference over paid calls. [semula](https://github.com/leejianrong/semula) is an OpenAI-compatible endpoint
whose answers are written by a coding agent (Haiku subagents) over MCP or CLI, and which records every
answer and replays it later with no agent. So the sim's model client is a plain OpenAI-style client pointed
at semula, with three modes:

| Mode | Who answers | Used for |
|---|---|---|
| Scripted | A deterministic stub in the sim | Tests, CI, the hosted demo's fallback |
| Record | Haiku subagents via semula, held calls answered in a loop | Authoring a scenario's behaviour once, offline, on this machine |
| Replay | semula's recordings, no agent | Reruns, the hosted browser demo, dataset regeneration |

Consequences that shape the design:

- **Throughput is tiny.** The workspace rule allows at most 2 subagents at once, and each answer takes
  seconds. Plan for well under one call a second while recording. A scenario therefore spends a *call
  budget in total calls*, not calls per second, and recording runs are paced by the answerers: the offline
  runner waits for an unanswered call (ADR-0017), it does not skip it.
- **Few heroes, batched crowds.** At most about 10 hero agents on timers; crowds are event-triggered and
  batched 20 to 30 observations a call. Replay is free, so a recorded scenario can be rerun at any scale and
  seed that reuses the same observations (the decision cache below).
- **Replay has two layers.** Our `decisions.jsonl` is the exact record (ADR-0017). semula's store is the
  cache that feeds it: its tolerant matching may serve a near-identical prompt, which is fine for reuse but
  is never what a replay relies on. The hosted demo is replay-only: an unrecorded prompt falls back to
  tier 1 and is logged. semula returns 424 for it.
- **No subscription behind a public product.** Record mode is a development tool on this machine. A hosted
  service answering strangers' sessions from Jian's subscription is not planned; check the subscription's
  terms before ever proposing it.

**Cost bounds** (still the design; if a paid API is ever wanted, prices are checked first and it is a
needs-human ask):

- *Sim-time clock, not wall-clock.* A model agent decides when its timer (default every 5 to 10 sim-seconds
  for hero agents, 30 for crowd) fires, or on an event (blocked 5 s, crossing arrived, new agent in range, a
  scenario trigger, a message addressed to it). Between decisions it executes its plan.
- *Budget per run:* a cap on calls per sim-second and a total call and token ceiling in the scenario. A
  priority queue serves, in order: human-flagged avatars, event-triggered hero agents, timers, crowd. When
  the budget runs out the rest stay in tier 1. 10 hero agents at one decision per 10 s over a 10-minute
  run is 600 calls, which two Haiku subagents can answer in recording; 100 heroes (6,000 calls) is not a
  recording-mode number.
- *Crowds are cheap.* Crowd agents are batched: one call carries 20 to 30 observations and returns a JSON
  array of actions. Everything is answered by Haiku subagents; a stronger model is only for a hero agent
  that Jian marks and pays for.
- *Caching.* The system prompt and scenario text are a cached prefix. A decision cache keys on the quantised
  observation hash (offline runs only), so a thousand people at the same kerb with the same view cost one call.
- *Async.* A call in flight never blocks the step; the answer applies at `t + K` (ADR-0017).

First slices use a scripted stub, so tests and demos cost nothing; semula record mode follows.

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
| 9 | semula model backend: OpenAI-style client, record and replay modes, batching of crowd observations, decision cache | new | 3 | Against a local semula in replay mode, a recorded scenario reruns with no agent and matches `sim_sha256`; an unrecorded prompt falls back and is logged; a batch of 25 observations is one call (record mode answered by hand or a Haiku subagent) |
| 10 | Browser spike: Godot web export of the viewer, `WebSocketPeer` client, against a local sim | new | 3 | A browser (Chromium and Firefox) loads a small tile, shows moving agents from a local `fraktal sim serve`, and a command round-trips; frame rate and load size recorded |
| 11 | Hosted browser demo: a session service (spawn a sim per visitor, concurrency cap, idle timeout), static client, deploy | new | 5 | Ten concurrent sessions hold 10 Hz on the chosen box; the 11th is refused politely; an idle session is reaped; replay-only models. **Needs-human:** hosting spend and the deploy |

Later cards (not created yet): economy v1 and places; crowd behaviour in dense squares; motorbikes and
tuk-tuks as agent kinds; delta-encoded snapshots; a native core when a profile shows the step above the
5,000-agent bar.

## Status after FRK-195 (2026-12-23)

`fraktal.sim.World` steps cars one tick (0.1 s) at a time over the existing junction graph, using
`plan_cars` (factored out of `simulate_cars`, behaviour unchanged), `kernels/simstep.py` (the IDM and
give-way rule of `traffic.simulate_interacting`, with a uniform-grid neighbour search in place of the
all-pairs matrices) and `kernels/simrng.py` (splitmix64, hashed from run key, car, tick and purpose).
`World.sim_sha256` chains a hash over every step; `checkpoint()` and `restore()` resume a run.

- The step matches the old all-pairs kernel to 1e-6 m over 400 steps on two crossing roads, so it is a
  faithful move, not a new model. The golden draws are checked against a plain-Python implementation of
  the same hash.
- Acceptance as written said "no car overlaps". The test measures what the old kernel could not promise:
  no car sits inside the car ahead in its lane (closest 1.5 m over 5 simulated minutes at 40 cars per
  km). Cars that cross at a junction can still pass close; the crossings slice (FRK-185) is where that
  is tightened.
- Speed, one thread, numba, a 2 km tile with 32 km of road, every car interacting: 960 cars 2.1 ms a
  step; 2,880 cars 15.5 ms; 5,760 cars 60 ms (1.7 times real time, the budget is 100 ms). So the
  5,000-agents-on-one-core bar of ADR-0016 is met at this density and a native core is not due. Cost
  grows faster than linear with density because the neighbour cell is 150 m; a smaller cell for
  slow roads is the first thing to try if it is ever needed.
- Not yet: cars never spawn or leave (routes are planned to the run's duration), people and drones are
  not in the step, and checkpoints are in memory (slice 2 writes them to a run directory).

## Status after FRK-196 (2026-12-23)

`fraktal sim-run WORLD --center LON LAT --out RUN [--commands in.jsonl]` writes a run directory and
`fraktal sim-replay WORLD RUN [--from-tick N]` rebuilds it from the logs and checks the hash (the
CLI is flat, so these are `sim-run` and `sim-replay`, not `sim run` and `sim replay`; the later
`sim serve` and `sim bake` follow the same naming). The code is `fraktal.simrun`.

- `run.json` records seed, config, tile, the hashes of the road graph and the command log, and
  `sim_sha256`; `commands.jsonl` holds the tick-stamped inputs; `states.parquet` has every car every
  `--keep-every` ticks; `checkpoints/ckpt_<tick>.npz` every `--checkpoint-every` ticks. `events.jsonl`
  is not written yet because nothing produces events until crossings (FRK-185) and scenarios.
- The one command so far is `speed_factor` (1 normal, 0 holds a car near a stop): enough to test the
  machinery; avatar control (slice 6) replaces it. A command stamped for tick *t* acts on the step
  from *t* to *t+1*, so the state at *t* is untouched (tested).
- Replay fails loudly, naming the problem, for an edited or cut-short log, an unknown kind or car, a tick
  outside the run or out of order, a different road graph, a missing checkpoint, and a run that does
  not reach the recorded hash. Bad input is refused before anything is written.
- Replay from a checkpoint on disk reaches the same hash as replay from tick 0.

## Status after FRK-185a (2026-12-23): people on a crossing-only network

FRK-185 is built in two PRs; this is the first. People are now in the stepped world, and they can
cross a road only on a painted zebra.

- `markings.zebra_crossings(road_lines, biome)` gives the zebras the scene draws, as data (position,
  road direction and width). The painter uses the same site list, and its output is byte-identical
  to before. A biome whose style has no zebras (rural, `khartoum_city`) has no crossings, and then
  nobody crosses a road at all.
- `walknet.build(graph, crossings)` makes the walking network: a footpath each side of every road,
  corners where footpaths meet at a junction, and one *cross* arc per zebra joining the two sides.
  Footpaths stop clear of the roads that meet at a junction; a dead end turns people round.
- `kernels/walkstep.py` steps people along arcs (pace, random stops, a seeded choice at each node, no
  U-turn unless forced) with hashed draws, so it is deterministic and resumable like the cars.
- `World(graph, seed, config, crossings)` with `SimConfig.people_per_km`; hash, checkpoint and
  `people_snapshot()` include people. `sim-run --people-per-km N` reads the world's biome for the
  zebras, `states.parquet` now has `kind` and `agent` columns (cars and people), and a replay refuses
  different crossings.
- Test: over 5 simulated minutes of 80 people per km, every sample that falls inside a carriageway
  lies on a zebra, and people did cross.
- Not yet (FRK-185b): cars do not slow for people and people do not wait for a gap, so people can
  still step in front of a car. Walkers also never leave the tile (they turn round at its edge).

## Status after FRK-185b (2026-12-23): cars and people react to each other

Cars give way to people on a zebra and people wait for a gap. Each tick people move first (looking
at where the cars are now), then the cars move, stopping for anyone standing on a crossing.

- **Cars.** `simstep` takes the list of busy crossings (`World._busy_crossings`: any crossing with
  a person on its arc). A car driving along that road (heading within about 37 degrees of the zebra's
  road, in a lane the zebra spans) treats the stop line, half the stripe depth plus half a metre
  ahead of its bumper, as a standing obstacle and brakes with the same Intelligent Driver Model as
  for a car ahead. A car already over the stripes carries on and clears them.
- **People.** At the end of a footpath, a person about to take a crossing waits at the kerb until no
  car on that road is inside its comfortable stopping distance (2 s plus braking at 3 m/s^2 plus 4 m),
  or sits on the stripes. After `assertive_s` (8 s) they step out whenever a car can still stop at
  full braking (0.5 s plus braking at 5 m/s^2 plus 4 m). A stopped car does not block them.
- **Tests** (`test_crossing_behaviour.py`): a car stops at the line for a person on the crossing and
  goes on when they leave; cars queue behind it without touching; a person waits for a passing car;
  an assertive person steps out in the smaller gap and the car stops at the line the whole time; over 5
  simulated minutes of 40 cars and 120 people per km at a busy junction no car and person ever
  overlap, people crossed, and cars stopped for them. With yielding switched off the same tests fail.
- **Speed.** 2,880 cars and 9,600 people on a 2 km grid take 18.5 ms a step (15.5 ms without
  people), well inside real time.
- **Cost of a wait.** A person at a kerb scans every car once a tick; fine at these sizes, but a
  neighbour grid for it is the first thing to add if a square of thousands of waiters ever matters.
- **Still open.** Cars that cross each other at a junction still pass close (priority junctions are
  the slice-1 rule); nobody despawns, so walkers turn round at the tile edge; no signals.

## Status after FRK-197 (2026-12-23): the sim server

`fraktal sim-serve WORLD --center LON LAT --out RUN [--port 8765]` runs one live session: the world
steps at real time (`--tick-s`, 0.1 s by default; it waits for the first viewer unless `--no-wait`),
and every connected client gets a binary snapshot each tick. The code is `fraktal.simserve`;
`simrun.RunWriter` (split out of `simrun.run`) writes the run directory incrementally, so a live
session is an ordinary run.

- **Wire format.** One JSON `hello` (tick, counts, field names, the command lead), then a frame per
  tick: `FSN1`, tick, car count, person count, and four float32 arrays (x, y, heading, speed) for
  cars and then for people: 16 bytes an agent, so 5,000 agents at 10 Hz is 0.8 MB/s (the plan's
  estimate of 20 bytes was a little high). Agents are identified by index (`car-0007`).
- **Commands.** A client sends `{"kind": "speed_factor", "car": "car-0003", "value": 0}`; the server
  stamps it for the tick two ahead, appends it to `commands.jsonl`, and acks with the tick. Bad JSON,
  a binary message, an unknown car or kind or an out-of-range value gets `{"error": ...}` and leaves
  the log alone.
- **Replay.** When the session ends (its last tick, or Ctrl-C) it writes `run.json`, and
  `fraktal sim-replay` reproduces its `sim_sha256` including the live commands (tested over a real
  socket and through the CLI as a subprocess).
- **Security.** No authentication, so it binds to localhost by default. The hosted demo (FRK-204)
  needs origin checks, per-visitor sessions and a cap before it faces the internet.
- **Dependency.** `websockets` (BSD-3-Clause, pure Python) in a new `sim` dependency group, included
  in `dev`, so `uv sync --group sim --no-dev` gives a runtime install of just the server.
- **Not yet.** One session per process; no player avatar (a client can only slow or hold a car, as in
  slice 2); no delta encoding. The Godot client is FRK-184.

## Status after FRK-184 (2026-12-23): the Godot live client

`godot --path godot -- --scene DIR --live ws://HOST:PORT` draws a `sim-serve` session (`Live` in
`godot/scripts/live.gd`, the live path of `Agents`). Snapshots are interpolated one tick behind the
server; the shapes are the ones the replay uses.

- **Avatar.** The player's car (Godot's own car physics) is sent as `{"kind": "avatar", x, y, heading,
  speed}` once per simulated tick. In the sim it is a neighbour of every car (they follow it and give
  way to it, and it has priority at an unmarked conflict) and a threat to every walker at a zebra.
  It is hashed and checkpointed, so a run with a player replays exactly (`avatar_off` when they switch
  mode or leave). One avatar per session; a second client is told it is taken.
- **Coordinates.** `sim-serve` and `scene` both default to the world's centre, so a matching `--size-m`
  puts both in the same tile frame.
- **Tests.** `tests/integration/test_godot_live.py` (skipped without Godot; CI has none) runs a server
  and the headless viewer and replays the run. `tests/unit/test_avatar.py` covers the sim side.
- **Not checked by a person yet.** The windowed experience (feel of driving among live traffic, frame
  rate with the live shapes) needs Jian's look on a display; the headless test covers protocol,
  counts, movement and replay only.
- **Limits.** The avatar is a point in the sim for walkers and a 4.5 m body for cars (the same IDM
  neighbour test): no collision response in the sim, so the viewer's own car physics remains the
  authority on contact. No reconnect.

## Status after FRK-198 (2026-12-23): bake a run for the renderers

`fraktal sim-bake WORLD RUN --out DIR --fps 12 [--start-s S --duration-s D] [--car-style mesh]`
writes `agents.json` and `people.json` in the format `render3d` and the Godot replay already read
(`Tracks.as_dict`: ids, t, x, y, heading, speed per agent per frame, millimetres). `render3d
--traffic --baked DIR` draws those tracks instead of simulating, and checks that the bake holds the
render's frame times (same fps, from 0), so the labels and `tracks.json` are made against the run.

- **How.** `simrun.bake` steps the run again from its inputs (not from `states.parquet`, so
  `keep_every` does not matter), applies the logged commands, requires the recorded hash at the end,
  and samples at the frame times: a frame on a tick is that tick's state exactly, one between two
  ticks is the linear blend (heading the short way round). Memory is one array per field of agents by
  frames, so a long run at a high fps should be baked in windows (`--start-s`, `--duration-s`).
- **Alive mask: not yet.** Nothing in the world spawns or despawns (walkers turn at the tile edge,
  cars keep their route), so every agent is in every frame and no mask is written. The slice that
  adds despawning (avatars, groups, scenarios) defines it; a renderer that ignores it would draw dead
  agents where they stopped.
- **Not verified here: the Blender render.** The acceptance "0 `tracks.json` mismatches against the
  label images on a pod render" needs Blender, which this machine does not have, and a paid pod. The
  fake-Blender render test (`test_render3d.py`) covers the wiring: the baked positions reach
  `scene/agents.json`, the tracks table is built from them, and a wrong fps is refused. The pod
  render is a needs-human ask on the card.

## Status after FRK-199 (2026-12-23): groups, roles and scripted avatars

`--group-share F --group-size LO HI` on `sim-run` and `sim-serve` (or `SimConfig.group_share`,
`group_size`): about a fraction F of the people each lead a group of LO to HI (the leader included),
chosen in index order from hashes of the run key, so a seed always makes the same groups.

- **Formation.** A member does not walk. Each tick they are put where their leader was `gap` metres of
  path ago, read from the leader's trail (its last 24 arcs and the distance walked at each entry).
  Pairs stand abreast (1.0 m behind, then every 1.2 m, 0.7 m either side of the path), so a group keeps
  its shape round corners and over a zebra, waits where the leader waits, and needs no steering. The
  group goes at its slowest member's pace. Members are people for everything else: cars yield to
  anyone on the stripes, whichever of the group it is.
- **Goal.** `{"kind": "group_goal", "group": "group-0003", "x": ., "y": .}` sends the leader to the
  footpath corner nearest the point (within 60 m); at each corner it takes the arc that is shortest to
  it (a Dijkstra table per goal, rebuilt when the set of goals changes), crossing only at zebras, and
  it stands on arrival. The footpath network is cut by every road, so which corners can reach each
  other is a property of the zebras: a goal the group cannot walk to is refused ("a road with no
  crossing is between them"), not left to wander.
- **Labels.** `Tracks.attrs` carries `group` ("group-0003", or "" alone) and `role` (`leader`,
  `member`, `walker`) per person: they are in the baked `people.json` and on each entry of
  `tracks.json`. Cars have none yet.
- **Scripted avatar, same code path.** `simrun.avatar_path(points, speed, start_tick, last_tick)`
  returns the `avatar` and `avatar_off` commands that drive a polyline, one a tick: the commands a
  client sends. There is no second route into `World.set_avatar`.
- **State.** The trail, distance and goal arrays are hashed, checkpointed and restored with the rest
  (`sim.PEOPLE_STATE`); run directories made before this slice do not replay (they lack the arrays).
- **Not yet.** Groups cannot form or dissolve during a run (`join` and `leave` come with the model
  backend), drivers have no groups, and members ignore random stops of their own (they stop with the
  leader).

## Status after FRK-200 (2026-12-23): scenario files

`fraktal sim-scenario WORLD FILE.yaml --out RUN` reads a scenario (`fraktal.scenario`), runs it as an
ordinary run directory and writes `metrics.json` beside `run.json`. Two examples are in `scenarios/`:
`road_closure.yaml` and `market_crossing.yaml`.

- **The file** has a name, `duration_s`, `seed`, `world` (`size_m`, optional `center`), `traffic`,
  `people` (density, group share and size), `events` and `metrics`. It is read into frozen dataclasses
  and any mistake is rejected naming the key: `events[1].group: no such group 'group-0007'`,
  `world.size: unknown key (did you mean 'size_m'?)`, `duration_s: -5 is outside 1.0 to 7200.0`. The
  hash in `run.json` (`meta.scenario_sha256`) is of the validated values, so reordering keys does not
  change it. Needs PyYAML (MIT), added to the `sim` group.
- **Events are commands.** `road_closure` (the road nearest `x, y`, default the tile's centre; `for_s`
  reopens it), `speed_factor`, `group_goal` (default: the corner nearest the centre the group can
  reach) and `scripted_avatar` become tick-stamped entries in `commands.jsonl`, checked before any
  file is written. So a scenario run replays to its hash and needs no scenario code to replay.
- **Road closures are new in the world.** A closure is a barrier across the road (`World.barriers`,
  hashed and checkpointed) that cars stop short of from both sides, by the same code as a car
  yielding at a busy zebra; cars past it carry on. Commands `road_close` and `road_open`.
- **Metrics:** `mean_speed`, `stopped_car_seconds` (the delay), `max_stopped_cars` (the queue),
  `crossings_completed` and `groups_arrived`. On the synthetic arterial a one-minute closure raises
  the stopped car-seconds and the queue as the card requires (a test); on a generated Manila tile the
  shipped closure scenario gives 222.6 stopped car-seconds and up to 6 cars stopped, against 20.7 and
  2 without it.
- **Not yet.** Conditional events (`when: ...`), populations by archetype, schedules, spawn and
  despawn, LLM avatars and the `llm_budget` key (slice 8 onward). Unknown keys are errors, so a file
  written for a later slice fails loudly rather than being half-run.

## Status after FRK-201 (2026-12-23): model agents, with a scripted model

`fraktal.mind` is the perception and action layer; the scenario file turns it on with a `mind:` key
(`scenarios/heroes_at_the_kerb.yaml`). No paid call is made anywhere: the only model is
`ScriptedModel`, a deterministic stand-in whose policy is any function of the observation.

- **Who.** Walkers who walk on their own (alone, or a group's leader): `mind.heroes: N` takes the first
  N, `mind.agents: [person-0003]` names them. A group member is refused ("ask the leader").
- **Observation.** `mind.observe` gives plain numbers and names (ego state, what it stands on, the
  kerb wait, its goal, its group and role, up to 8 people and cars within 30 m with relative bearing,
  closed roads within 50 m, and the notes it wrote itself); `mind.render` turns it into one fixed
  text, with the instructions last, so the prefix caches.
- **Actions** are a closed set, validated: `continue`, `wait(seconds)`, `go_to(x, y)` (the footpath
  corner nearest, within 60 m, that the walker can reach), `speed_pref(slow|normal|fast)`, `say`,
  `note`. `follow`, `cross_at`, `turn_at_next`, `join` and `leave` are refused as "not available
  yet". An invalid, unreachable or unavailable answer becomes `continue` and the reason is logged
  with the raw answer; tier 0 steering is untouched either way.
- **Clock and budget are sim time.** Each hero asks on a timer (spread over the period) and at once
  when kept waiting at a kerb (`blocked_s`). The budget is a token bucket over ticks (`calls_per_s`)
  with a ceiling (`total_calls`); blocked requests are served before timers, and what the budget
  cannot serve is dropped (that walker stays on its rules). A test replaces the wall clock with a
  function that raises, and checks the ceiling and the per-window rate. Nothing depends on how fast
  a model answers.
- **Decisions are the record.** Each call is one line of `decisions.jsonl` (tick, `apply_tick = tick +
  latency`, agent, reason, observation hash, raw answer, the action applied, fallback reason).
  `RunWriter.schedule_decision` logs and queues it; `replay` and `bake` read the file and apply the
  same actions at the same ticks, so a run with model agents replays to its `sim_sha256` with no model
  at all, and a resumed checkpoint reaches it too. `run.json` has `decisions_sha256`; an edited file
  is refused. Within a tick the commands act first, then the decisions in log order.
- **State.** `p_pref` (a walker's speed preference) is new hashed, checkpointed state; `p_pace` is
  derived from it. Metrics `model_calls` and `model_fallbacks` are in `metrics.json`.
- **Not yet.** A real backend: a model call here is a synchronous function, so a slow answerer would
  stall the tick it is asked at, which is what the offline runner wants (ADR-0017: it waits for an
  unanswered call) and not what a live session wants; the semula backend (FRK-202) adds the
  record, replay and live modes. Cars and drones have no model agents. The default scripted policy
  is deliberately simple.

## Status after FRK-202 (2026-12-23): the semula backend

`fraktal.semula_model.SemulaModel` is a `mind.Model` over semula's OpenAI-compatible
`/v1/projects/<project>/chat/completions` (standard library only; `SEMULA_URL` picks the server,
`SEMULA_API_KEY` is read from the environment and never written). Select it in a scenario with
`mind: {model: semula, semula: {project: fraktal, batch: 25}}`.

- **Record** (semula in record mode): the first time a prompt is seen the call is parked until a Haiku
  subagent answers it over semula's MCP or CLI; the answer is stored. **Replay** (semula in replay
  mode): the same scenario reruns with no agent and gets the same answers, so the same
  `decisions.jsonl` and `sim_sha256`. The hosted demo can use either semula replay or the run's own
  `decisions.jsonl`, which needs no server at all.
- **Unrecorded prompt**: semula answers 424, the client raises `ModelUnavailable`, and the walker stays
  on its rules (`continue`); the decision is logged with `no answer: nothing recorded for this prompt`
  and counts in `model_fallbacks`. Nothing is invented.
- **Batching**: a chunk of up to `batch` observations is one request (the prompt numbers them and the
  answer is a JSON list of the same length); a wrong-length list counts as no answer for each. Because a
  batch needs walkers asked on the same tick, a semula scenario does not stagger its timers (the
  scripted model does). The budget still counts per observation, so a 25-walker crowd needs
  `calls_per_s` of at least 25 to be served in one tick.
- Checked against fake servers (record, replay, 424, 404, unreachable, key header). Checked once against
  a real semula 0.8.0 in replay mode: the project has to exist (an unknown project is HTTP 404), which
  the error now says. Not yet run: a real record session with a Haiku subagent answering (that needs
  a person to start the answerer loop; see below).

To record a scenario: start semula in record mode (`uv run semula serve` in the semula repo, `SEMULA_MODE=record`),
create the project (`POST /api/v1/projects {"id": "fraktal"}`), run `fraktal sim-scenario` with a `model: semula`
scenario, and have a coding agent answer the parked calls (`semula pending`, `semula answer`). Then
switch the project to replay.

## Status after FRK-203 (2026-12-24): the viewer runs in a browser

`scripts/godot/export_web.py` exports the Godot viewer with one tile packed in; `?live=ws://...` points
it at a `sim-serve` (details and the measurements in `godot/README.md`, section 3c). A Firefox run
through `scripts/godot/web_probe.mjs` (and `tests/integration/test_godot_web.py`) shows 13 people and 8
cars moving from a local sim, 57 fps with software GL, and the avatar's commands acknowledged every tick;
Chromium works too but only reached 1 fps on this GPU-less box, so its frame rate is unmeasured.
Download size is the main cost for the hosted demo (about 10 MB wasm gzipped plus the tile pack):
FRK-204 should serve the tile from a file next to the page and use Brotli or gzip. Open: a real-GPU
frame rate, a bigger tile, and mobile browsers.

## Status after FRK-204, local part (2026-12-24): the session gateway

`fraktal sim-host WORLD` (`fraktal.simhost`) is the hosted demo's backend: one WebSocket port, one
`sim-serve` child process per visitor, relayed both ways. Nothing is deployed and nothing is spent;
the box, its monthly cost and the production deploy wait for Jian (needs-human on the card).

- **Cap**: `--capacity` (default 10). The place is counted before the child starts, so a rush cannot
  overshoot it. The visitor past it gets `{"refused": "busy", "capacity", "retry_after_s"}` and close
  code 1013 (try again later); nothing is started.
- **Reaping**: a session ends when the visitor leaves, after `--idle-s` (default 30) without a
  message from them, or after `--session-s` (default 900). The visitor is told (`{"closing": ...}`),
  the child is stopped and its run directory removed. The viewer sends `{"kind": "ping"}` every 5 s
  (`sim-serve` answers `{"pong": tick}`), so a watcher who sends nothing else is not dropped.
- **Failure**: a child that exits or never listens ends that session (`child_exited`), not the host.
- **Measured here** (16 threads, 31 GB, 300 to 400 m tile, 25 cars/km, 40 people/km): ten concurrent
  visitors each received 10.07 frames a second, started in 1.1 to 1.5 s, the eleventh was refused, and
  an idle one was closed at 20.9 s with `--idle-s 20`. The box has headroom, so a smaller machine may
  hold fewer; measure there before fixing the cap.
- **Models**: replay-only is a property of the scenario the child runs (a recorded `decisions.jsonl`
  or semula in replay mode); the gateway has none and no auth: put TLS and any access control in a
  reverse proxy. The children currently run the plain traffic and people sim; wiring a recorded
  scenario into them is the remaining step before a public demo.
- **Still open for FRK-204**: the box and cost, the deploy (static client plus this gateway behind TLS),
  a scenario-driven child with recorded model agents, and log rotation of the per-session run dirs
  (they are deleted at the end of a session already).

## Status after FRK-205 (2026-12-28): a real semula record session

Done end to end on this machine, no paid API: a local semula 0.8.0 (`uv run semula serve` in the semula
repo, `SEMULA_MODE=record`, its own data directory, project `fraktal` made with `semula project create`
and put in record mode) and `fraktal sim-scenario ... scenarios/heroes_semula.yaml` with
`SEMULA_URL` set. The run blocks on each parked call; a Haiku subagent looped `semula pending --wait`,
`semula show` and `semula answer --file`, told to answer one action per numbered observation, in order, as a bare JSON list, and to stop after two empty waits. Four walkers, six
rounds, 24 decisions in six batched requests, none refused; answers were varied and plausible (waits at
busy spots, a note, a greeting). Switching the project to replay and rerunning gave the same
`sim_sha256` and a byte-identical `decisions.jsonl` with no agent. The recording is committed under
`scenarios/recordings/heroes_semula/` with its semula export.

What the session taught: the answerer needs the full prompt format only (no extra hints); the batch
answer format (a JSON list in order) was followed without mistakes; the sim blocks while it waits, so a
record run is paced by the answerer (about a minute for this scenario). The `go_to` action was not
used by the agent in this run, so its fallback path against a model answer is only covered by tests.

## Findings from the FRK-205 answerer's report (2026-12-28)

The Haiku subagent answered all six calls and handed back three points, recorded here so they are not lost:

- `semula answer --file` rejected a valid JSON list ("The message needs content or tool_calls"); `answer
  --text '<json list>'` worked every time. Use `--text` for a batch answer. Worth a look in semula
  (does `--file` expect a whole message body?); not changed here.
- A batch prompt says "a single JSON list" at the top but every observation ends with "Answer with one
  JSON object". The agent followed the top. Dropping the repeated per-observation instruction in
  `batch_prompt` would remove the mixed signal, but it changes the prompt text and so invalidates the
  committed semula export for `heroes_semula` (the recorded-model path, keyed by walker and tick, is
  unaffected). Do it together with the next re-recording.
- Observations often list few or no neighbours, so a choice rests on little context. A richer
  observation (the road ahead, kerb and crossing distance, the goal's direction) would give a model
  more to decide on; that is a design step for the economy and places work, not a fix.

## Resolved (FRK-209): hashes across machines

The recorded scenario gave a different `sim_sha256` on CI than on the machine that recorded it. Hashing
each stage on both machines showed the world files, the road graph and the crossings were bit-identical
and the first difference was car speed at tick 8. Cause: the C library. CI had glibc 2.43 and the dev
machine 2.39, and `hypot` and `arctan2` differ in the last bit between them (`sin`, `cos`, `**` and
`sqrt` did not, over 200k random inputs). It is not the CPU (a generic numba CPU target changed nothing),
numba, or fused multiply-add. The car kernel's conflict test calls `hypot`, so one ulp became a
different speed, then a different hash.

Fix: `kernels/detmath.py` computes `hypot` as `sqrt(x*x + y*y)` and `atan2` with a Cephes rational
polynomial, using only `+ - * /` and `sqrt`, which IEEE 754 rounds exactly. Every call in the sim path
(cars, walking, routes, observations, avatar paths) uses it. After the change all 1,200 ticks agree
between the two machines, array by array, and the recorded scenario's hash is pinned in a test (it is
now `df8bfb09...`; the decisions did not change). `scripts/stage_hashes.py` prints per-stage hashes to
compare two machines if this ever breaks again. What this does not claim: other libm functions
(`sin`, `cos`) are used in the sim and agree on these two glibc versions, not by contract; a third
environment is checked by the pinned hash failing, not before.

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

## Decisions (Jian, 2026-12-23)

1. The order is accepted: dataset generator first, live sandbox second, browser third.
2. 5,000 agents at real time on one core is the trigger for a native core.
3. Model use is Haiku subagents, semula and scripted NPCs, as far as possible; no paid API planned. This
   became the model backend in section 3 and slice 9.
4. The hosted browser demo is in this milestone: slices 10 and 11. The demo shares the engine and replays
   recorded answers, so it can ship before any model is live.

Still open: which box hosts the demo and its monthly cost (a needs-human ask on slice 11), and whether
semula's tolerant matching should have a strict mode for exact replay (a request for its board, not here).
