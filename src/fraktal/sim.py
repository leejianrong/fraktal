"""A stepped world of cars (ADR-0016, ADR-0017): the live and offline simulation core, first slice.

``fraktal.agents.simulate_cars`` plans every car's whole clip in one call. ``World`` holds the same
cars as arrays and advances them one fixed step (``SIM_DT``) at a time, so something can change
between steps (later slices: commands, crossings, avatars, LLM decisions). It is additive: the
offline planner is untouched.

State is struct-of-arrays, cars are ordered by stable index, and every random draw is a hash of
``(run key, car, tick, purpose)`` (``kernels.simrng``), so a run is a function of
``(graph, seed, config)`` and can be stopped and resumed. ``World.sim_sha256`` chains a hash over
every step.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fraktal.agents import (
    GRID_M,
    SIM_DT,
    AgentError,
    Graph,
    TrafficConfig,
    _check_side,
    plan_cars,
)
from fraktal.ids import substream
from fraktal.kernels import simrng, simstep, traffic

PURPOSE_PATIENCE = 1  # how long a car waits at a crossing before it stops giving way


@dataclass(frozen=True)
class SimConfig:
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    duration_s: float = 600.0  # how long every route must keep going
    patience_s: float = 5.0  # a car that has stood still this long stops giving way
    patience_jitter: float = 0.25  # each car's patience is this fraction either side, by hash
    cell_m: float = 150.0  # neighbour grid; see ``simstep.step_cars``


def _join(parts: list[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
    return np.concatenate(parts) if parts else np.zeros(0)


def run_key(seed: int) -> int:
    """The 64-bit key every draw of a run is hashed from; the only use of ``substream`` per step."""
    return int(substream(seed, "sim").integers(0, 2**63, dtype=np.int64))


class World:
    """Cars on a road graph, advanced one tick (``SIM_DT`` seconds) at a time."""

    def __init__(self, graph: Graph, seed: int, config: SimConfig | None = None) -> None:
        self.config = config or SimConfig()
        tc = self.config.traffic
        _check_side(tc.drive_side)
        if tc.cars_per_km < 0 or self.config.duration_s <= 0:
            raise AgentError("cars_per_km must not be negative and duration_s must be positive")
        self.seed = seed
        self.key = run_key(seed)
        n = int(round(tc.cars_per_km * graph.total_length_m() / 1000.0)) if graph.edges else 0
        paths, s0, v0 = plan_cars(graph, n, self.config.duration_s, seed, tc) if n else ([], [], [])
        self.ids = [f"car-{k:04d}" for k in range(n)]
        sizes = np.array([len(p.s) for p in paths], dtype="int64")
        self._off = np.concatenate([[0], np.cumsum(sizes)]).astype("int64")
        self._rxy = np.vstack([p.xy for p in paths]) if paths else np.zeros((0, 2))
        self._rhead = _join([p.heading for p in paths])
        self._rrank = _join([p.rank for p in paths])
        brake = tc.max_brake * 0.8
        self._rprof = _join(
            [traffic.braking_profile(p.cap[None, :], GRID_M, brake)[0] for p in paths]
        )
        self._lens = (sizes * GRID_M).astype("float64")
        self.s = np.array(s0, dtype="float64")
        self.v = np.array(v0, dtype="float64")
        self.waited = np.zeros(n)
        self.factor = np.ones(n)  # set by ``speed_factor`` commands
        jitter = simrng.uniform(self.key, np.arange(n), 0, PURPOSE_PATIENCE) * 2.0 - 1.0
        self._patience = self.config.patience_s * (1.0 + self.config.patience_jitter * jitter)
        self.tick = 0
        self._chain = hashlib.sha256(f"fraktal-sim-1|{self.key}|{n}".encode()).digest()

    @property
    def t(self) -> float:
        return self.tick * SIM_DT

    @property
    def sim_sha256(self) -> str:
        """Hash chained over the state after every step so far (and the start)."""
        return self._chain.hex()

    def step(self, n: int = 1) -> None:
        tc = self.config.traffic
        for _ in range(n):
            simstep.step_cars(
                self.s, self.v, self.waited, self._patience, self.factor,
                self._off, self._rxy, self._rhead, self._rprof, self._rrank, self._lens,
                ds=GRID_M, dt=SIM_DT, accel=tc.max_accel, comfort_brake=tc.comfort_brake,
                max_brake=tc.max_brake * 2.0, cell_m=self.config.cell_m,
            )  # fmt: skip
            self.tick += 1
            h = hashlib.sha256(self._chain)
            h.update(self.tick.to_bytes(8, "little"))
            h.update(self.s.tobytes())
            h.update(self.v.tobytes())
            h.update(self.waited.tobytes())
            h.update(self.factor.tobytes())
            self._chain = h.digest()

    def speed_factor(self, car: str, value: float) -> None:
        """Command: scale one car's free-road speed (1 normal, 0 hold it near a stop)."""
        if not 0.0 <= value <= 1.5:
            raise AgentError("speed factor must be between 0 and 1.5")
        try:
            self.factor[self.ids.index(car)] = value
        except ValueError:
            raise AgentError(f"no such car: {car}") from None

    def snapshot(self) -> dict[str, np.ndarray[Any, Any]]:
        """Position, heading (radians anticlockwise from east) and speed of every car now."""
        n = len(self.ids)
        x, y, head = np.empty(n), np.empty(n), np.empty(n)
        for i in range(n):  # one interpolation per car, not a hot loop
            a, b = self._off[i], self._off[i + 1]
            at = np.minimum(self.s[i] / GRID_M, b - a - 1.0)
            k = int(at)
            w = at - k
            k2 = min(k + 1, b - a - 1)
            x[i] = self._rxy[a + k, 0] * (1 - w) + self._rxy[a + k2, 0] * w
            y[i] = self._rxy[a + k, 1] * (1 - w) + self._rxy[a + k2, 1] * w
            head[i] = self._rhead[a + k] * (1 - w) + self._rhead[a + k2] * w
        return {
            "x": x,
            "y": y,
            "heading": (head + math.pi) % (2 * math.pi) - math.pi,
            "speed": self.v.copy(),
        }

    def checkpoint(self) -> dict[str, Any]:
        """What changes as a run goes on; routes are rebuilt from ``(graph, seed, config)``."""
        return {
            "tick": self.tick,
            "chain": self._chain,
            "s": self.s.copy(),
            "v": self.v.copy(),
            "waited": self.waited.copy(),
            "factor": self.factor.copy(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        if len(state["s"]) != len(self.ids):
            raise AgentError("checkpoint is from a world with a different number of cars")
        self.tick, self._chain = int(state["tick"]), bytes(state["chain"])
        self.s[:], self.v[:], self.waited[:] = state["s"], state["v"], state["waited"]
        self.factor[:] = state["factor"]


__all__ = ["PURPOSE_PATIENCE", "SimConfig", "World", "run_key"]
