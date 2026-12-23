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
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fraktal import walknet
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
from fraktal.kernels import simrng, simstep, traffic, walkstep
from fraktal.kernels.simrng import PURPOSE_PATIENCE
from fraktal.markings import Zebra


@dataclass(frozen=True)
class SimConfig:
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    duration_s: float = 600.0  # how long every route must keep going
    patience_s: float = 5.0  # a car that has stood still this long stops giving way
    patience_jitter: float = 0.25  # each car's patience is this fraction either side, by hash
    cell_m: float = 150.0  # neighbour grid; see ``simstep.step_cars``
    people_per_km: float = 0.0  # per kilometre of road, both sides together
    walk_speed_mps: float = 1.4
    walk_spread: float = 0.2  # each person's pace is the walking speed times 1 +- this
    stops_per_min: float = 2.0  # how often someone stops (to chat, look, wait)
    stop_s: tuple[float, float] = (2.0, 8.0)  # how long a stop lasts
    assertive_s: float = 8.0  # after this long at a kerb a person steps out in a smaller gap


def _join(parts: list[np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
    return np.concatenate(parts) if parts else np.zeros(0)


def run_key(seed: int) -> int:
    """The 64-bit key every draw of a run is hashed from; the only use of ``substream`` per step."""
    return int(substream(seed, "sim").integers(0, 2**63, dtype=np.int64))


class World:
    """Cars and people on a road graph, advanced one tick (``SIM_DT`` seconds) at a time.

    People walk the footpaths and cross only at ``crossings`` (painted zebras, from
    ``markings.zebra_crossings``): see ``walknet``.
    """

    def __init__(
        self,
        graph: Graph,
        seed: int,
        config: SimConfig | None = None,
        crossings: Sequence[Zebra] = (),
    ) -> None:
        self.config = config or SimConfig()
        tc = self.config.traffic
        _check_side(tc.drive_side)
        c = self.config
        if tc.cars_per_km < 0 or c.people_per_km < 0 or c.duration_s <= 0 or c.walk_speed_mps <= 0:
            raise AgentError("densities must not be negative; duration and walk speed positive")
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
        self.crossings = list(crossings)
        self.avatar = np.zeros((0, 4))  # x, y, heading, speed of the player's car, if there is one
        self._init_people(graph, n)
        self.tick = 0
        self._chain = hashlib.sha256(f"fraktal-sim-1|{self.key}|{n}".encode()).digest()

    def _init_people(self, graph: Graph, n_cars: int) -> None:
        c = self.config
        count = int(round(c.people_per_km * graph.total_length_m() / 1000.0)) if graph.edges else 0
        self.net = walknet.build(graph, self.crossings) if count else None
        self.people_ids = [f"person-{k:04d}" for k in range(count)]
        self.p_arc = np.zeros(count, dtype="int64")
        self.p_pos = np.zeros(count)
        self.p_stop = np.zeros(count)  # seconds a person still has to stand
        self.p_pace = np.zeros(count)
        self.p_next = np.full(count, -1, dtype="int64")  # crossing arc a person waits to take
        self.p_wait = np.zeros(count)  # seconds they have waited for a gap
        z = self.crossings
        self._zebras = (
            np.array([c.x for c in z]),
            np.array([c.y for c in z]),
            np.array([c.tx for c in z]),
            np.array([c.ty for c in z]),
            np.array([c.road_width_m / 2.0 for c in z]),
            np.array([c.depth_m for c in z]),
        )
        if self.net is None:
            return
        rng = substream(self.seed, "pedestrians")
        walkable = np.flatnonzero(self.net.arc_kind != walknet.CROSS)
        if len(walkable) == 0:
            raise AgentError("the roads have no footpaths to walk on")
        weight = self.net.arc_len[walkable]
        self.p_arc = walkable[rng.choice(len(walkable), size=count, p=weight / weight.sum())]
        self.p_pos = rng.uniform(0.0, 1.0, count) * self.net.arc_len[self.p_arc]
        self.p_pace = c.walk_speed_mps * (1.0 + c.walk_spread * rng.uniform(-1.0, 1.0, count))

    @property
    def t(self) -> float:
        return self.tick * SIM_DT

    @property
    def sim_sha256(self) -> str:
        """Hash chained over the state after every step so far (and the start)."""
        return self._chain.hex()

    def step(self, n: int = 1) -> None:
        """Advance ``n`` ticks. Each: people move (looking at where the cars are now), then the
        cars move (stopping for anyone now standing on a crossing)."""
        tc = self.config.traffic
        for _ in range(n):
            busy = None
            if self.net is not None:
                x, y, heading = self.car_positions()
                av = self.avatar  # people look for a gap in the player's car too
                cars = (
                    np.concatenate([x, av[:, 0]]),
                    np.concatenate([y, av[:, 1]]),
                    np.concatenate([heading, av[:, 2]]),
                    np.concatenate([self.v, av[:, 3]]),
                )
                walkstep.step_people(
                    self.p_arc, self.p_pos, self.p_stop, self.p_pace, self.p_next, self.p_wait,
                    self.net, cars, self._zebras, key=self.key, tick=self.tick, dt=SIM_DT,
                    stops_per_min=self.config.stops_per_min, stop_s=self.config.stop_s,
                    assertive_s=self.config.assertive_s,
                )  # fmt: skip
                busy = self._busy_crossings()
            simstep.step_cars(
                self.s, self.v, self.waited, self._patience, self.factor,
                self._off, self._rxy, self._rhead, self._rprof, self._rrank, self._lens,
                ds=GRID_M, dt=SIM_DT, accel=tc.max_accel, comfort_brake=tc.comfort_brake,
                max_brake=tc.max_brake * 2.0, cell_m=self.config.cell_m, busy=busy,
                avatar=self.avatar,
            )  # fmt: skip
            self.tick += 1
            h = hashlib.sha256(self._chain)
            h.update(self.tick.to_bytes(8, "little"))
            h.update(self.s.tobytes())
            h.update(self.v.tobytes())
            h.update(self.waited.tobytes())
            h.update(self.factor.tobytes())
            for a in (self.p_arc, self.p_pos, self.p_stop, self.p_next, self.p_wait, self.avatar):
                h.update(a.tobytes())
            self._chain = h.digest()

    def speed_factor(self, car: str, value: float) -> None:
        """Command: scale one car's free-road speed (1 normal, 0 hold it near a stop)."""
        if not 0.0 <= value <= 1.5:
            raise AgentError("speed factor must be between 0 and 1.5")
        try:
            self.factor[self.ids.index(car)] = value
        except ValueError:
            raise AgentError(f"no such car: {car}") from None

    def set_avatar(self, x: float, y: float, heading: float, speed: float) -> None:
        """Command: the player's car is here, pointing and moving so (tile metres, radians)."""
        if not (np.isfinite([x, y, heading, speed]).all() and 0.0 <= speed < 100.0):
            raise AgentError("avatar pose must be finite, with a speed from 0 to 100 m/s")
        self.avatar = np.array([[x, y, heading, speed]])

    def clear_avatar(self) -> None:
        self.avatar = np.zeros((0, 4))

    def snapshot(self) -> dict[str, np.ndarray[Any, Any]]:
        """Position, heading (radians anticlockwise from east) and speed of every car now."""
        x, y, head = self.car_positions()
        return {
            "x": x,
            "y": y,
            "heading": (head + math.pi) % (2 * math.pi) - math.pi,
            "speed": self.v.copy(),
        }

    def car_positions(self) -> tuple[np.ndarray[Any, Any], ...]:
        """x, y and heading (unwrapped) of every car now."""
        return simstep.car_positions(self.s, self._off, self._rxy, self._rhead, self._lens, GRID_M)

    def _busy_crossings(self) -> tuple[np.ndarray[Any, Any], ...] | None:
        """The crossings someone is standing on right now (cars stop for these)."""
        assert self.net is not None
        on = self.net.arc_kind[self.p_arc] == walknet.CROSS
        if not on.any():
            return None
        ks = np.unique(self.net.arc_cross[self.p_arc[on]])
        return tuple(a[ks] for a in self._zebras)

    def people_snapshot(self) -> dict[str, np.ndarray[Any, Any]]:
        """Position, heading and speed (0 while standing) of every person now."""
        n = len(self.people_ids)
        if self.net is None:
            z = np.zeros(0)
            return {"x": z, "y": z.copy(), "heading": z.copy(), "speed": z.copy()}
        net = self.net
        first = net.arc_off[self.p_arc]
        segments = net.arc_off[self.p_arc + 1] - first - 1
        at = np.minimum(self.p_pos / net.arc_len[self.p_arc], 1.0) * segments
        k = np.minimum(at.astype("int64"), segments - 1)
        w = (at - k)[:, None]
        a, b = net.pts[first + k], net.pts[first + k + 1]
        xy = a * (1 - w) + b * w
        head = np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
        speed = np.where((self.p_stop > 0.0) | (self.p_next >= 0), 0.0, self.p_pace)
        assert xy.shape == (n, 2)
        return {"x": xy[:, 0], "y": xy[:, 1], "heading": head, "speed": speed}

    def checkpoint(self) -> dict[str, Any]:
        """What changes as a run goes on; routes are rebuilt from ``(graph, seed, config)``."""
        return {
            "tick": self.tick,
            "chain": self._chain,
            "s": self.s.copy(),
            "v": self.v.copy(),
            "waited": self.waited.copy(),
            "factor": self.factor.copy(),
            "p_arc": self.p_arc.copy(),
            "p_pos": self.p_pos.copy(),
            "p_stop": self.p_stop.copy(),
            "p_next": self.p_next.copy(),
            "p_wait": self.p_wait.copy(),
            "avatar": self.avatar.copy(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        if len(state["s"]) != len(self.ids) or len(state["p_arc"]) != len(self.people_ids):
            raise AgentError("checkpoint is from a world with a different number of cars or people")
        self.tick, self._chain = int(state["tick"]), bytes(state["chain"])
        self.s[:], self.v[:], self.waited[:] = state["s"], state["v"], state["waited"]
        self.factor[:] = state["factor"]
        for name in ("p_arc", "p_pos", "p_stop", "p_next", "p_wait"):
            getattr(self, name)[:] = state[name]
        self.avatar = np.array(state["avatar"], dtype="float64").reshape(-1, 4)


__all__ = ["PURPOSE_PATIENCE", "SimConfig", "World", "run_key"]
