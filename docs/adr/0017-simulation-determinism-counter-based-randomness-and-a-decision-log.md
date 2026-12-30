# ADR-0017: Simulation determinism: counter-based randomness, a command log and an LLM decision log

- Status: Accepted (2026-12-23, Jian)
- Date: 2026-12-23
- Deciders: Jian
- Plan: [docs/research/multi-agent-simulation-plan.md](../research/multi-agent-simulation-plan.md)

## Context

ADR-0003 says randomness comes only from `fraktal.ids.substream` and that world generation has no global
RNG, wall-clock time or unordered iteration. A live simulation adds three things ADR-0003 did not meet:
a stepped loop where each agent draws many times, inputs that arrive in real time (a player's controls),
and LLM calls, which are neither free nor reproducible (a hosted model can change under a fixed model name,
and temperature 0 is not a guarantee).

## Decision

1. **Randomness.** `substream(seed, "sim")` yields one 64-bit key per run. Every draw in a kernel is a pure
   hash of `(key, agent_id, tick, purpose)` (a counter-based generator such as splitmix64 or Philox, written
   as a numba function). No generator state is carried between steps, so draws do not depend on agent order,
   on how many agents exist, or on whether a run was stopped and resumed. Python-side code that needs a stream
   (scenario setup) uses `substream(seed, f"sim.{purpose}")` as ADR-0003 says.
2. **Order.** Agents are stored sorted by stable ID; neighbour search visits cells and agents in sorted order;
   a step runs on one thread with no `fastmath`. Guarantee: byte-identical on one environment; the sim state is also
   bit-identical across machines now that `hypot` and `atan2` come from exact operations
   (`kernels/detmath.py`, FRK-209: the C library's last bit differed between glibc versions), checked by
   a pinned scenario hash on CI. Rasters keep the ADR-0003 limit.
3. **Time.** The sim clock is the tick count. Wall-clock time paces a live session but never enters state.
4. **Commands.** Live input (a player's controls, a spawn, a trigger) is stamped with the tick it takes
   effect on and appended to `commands.jsonl`. The server picks that tick (current tick plus a fixed lead);
   late input waits for the next one.
5. **LLM decisions.** A model call is requested at tick *t* and applied at tick *t + K*, with *K* fixed per
   agent class in sim time, whatever the real latency was (live pacing waits if a reply is late; the offline
   runner never runs ahead of an unanswered call). Every call is logged to `decisions.jsonl`: agent, tick
   requested, tick applied, model ID, prompt hash, the observation, the raw reply, the parsed action. The
   log, not the model, is what makes a run replayable.
6. **Run identity.** A run is `(world id, seed, config, scenario, commands, decisions, generator version)`.
   Its `sim_sha256` hashes the state trajectory. Replay reads the logs, makes no model calls and must
   reproduce `sim_sha256`. Re-running with a live model, a different model or a different prompt is a new run
   with a new ID, never a replay.
7. **Resume.** A checkpoint (state arrays plus tick) written every N ticks must resume to the same hash as an
   uninterrupted run. This is a test, and it is what makes long runs on rented pods safe to kill.

## Alternatives considered

| Option | Why not |
|--------|---------|
| One `Generator` per agent, state carried | Resume needs every generator's state; adding an agent kind shifts nothing but the bookkeeping is heavy and not numba-friendly |
| `substream(seed, f"agent.{id}.tick.{n}")` per draw | Obeys ADR-0003 to the letter but hashes and builds a PCG64 per draw: far too slow in a hot loop |
| Trust temperature 0 and a pinned model name | Hosted models change; one flipped token changes a whole society's future |
| Let the model run ahead in wall time | Replay would differ from live whenever latency differed |

## Consequences

ADR-0003 still holds: the key comes from `substream`. Counter-based draws are a small, golden-tested kernel.
Decision logs are the largest artefact of an LLM run, so they are compressed and content-addressed with the run.
Golden tests cover the hash function, one stepped run and a resume.
