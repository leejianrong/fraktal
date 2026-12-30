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
from fraktal.kernels.detmath import atan2, hypot
from fraktal.kernels.simrng import PURPOSE_GROUP, PURPOSE_GROUP_SIZE, PURPOSE_PATIENCE
from fraktal.markings import Zebra

PEOPLE_STATE = (  # what a step changes about people: hashed, checkpointed, restored
    "p_arc", "p_pos", "p_stop", "p_next", "p_wait",
    "p_dstart", "p_goal", "p_trail_arc", "p_trail_d0", "p_pref",
)  # fmt: skip
TRAIL_ARCS = 24  # arcs a group leader remembers: far more than a formation is long
GAP_M, ROW_M, LATERAL_M = 1.0, 1.2, 0.7  # a group's formation: first row, row spacing, half width
MAX_GOAL_M = 60.0  # a group goal must be this close to a footpath corner
MAX_WAIT_S = 120.0  # the longest a walker is told to stand
PREF_RANGE = (0.5, 1.5)  # a walker's speed preference, times their pace
MAX_CLOSE_M = 30.0  # a road closure is placed on the nearest road within this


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
    group_share: float = 0.0  # fraction of the people who lead a group (FRK-199)
    group_size: tuple[int, int] = (2, 5)  # people in a group, leader included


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
        self.barriers = np.zeros(
            (0, 6)
        )  # closed roads: x, y, tx, ty, half width, depth (as zebras)
        self._graph = graph
        self._init_people(graph, n)
        self._init_groups()
        self.p_pace0 = self.p_pace.copy()  # the pace a person has at ``p_pref`` 1
        self.p_pref = np.ones(len(self.people_ids))  # a person's own speed preference (a command)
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

    def _init_groups(self) -> None:
        """Some people walk as a group: a leader and members who keep a formation behind them.

        Group by group in index order: a person leads one with chance ``group_share`` (a hash of
        the run key), and the next ``size - 1`` people join. The group goes at its slowest
        member's pace. Members stand at ``GAP_M`` plus a row each two behind the leader, one each
        side (``LATERAL_M``): pairs abreast.
        """
        n, c = len(self.people_ids), self.config
        lo, hi = c.group_size
        if not 0.0 <= c.group_share <= 1.0 or not 2 <= lo <= hi:
            raise AgentError("group_share is 0 to 1 and group_size is (low, high) with low >= 2")
        self.p_lead = np.full(n, -1, dtype="int64")  # own index: leader; another: their leader
        self.p_gap = np.zeros(n)  # metres of path behind the leader
        self.p_lat = np.zeros(n)  # metres to the left of the path (negative: right)
        self.p_group = np.full(n, -1, dtype="int64")
        self.p_goal = np.full(n, -1, dtype="int64")  # a leader's goal node; -1 none, -2 arrived
        self.p_dstart = np.zeros(n)  # metres walked when the person entered their current arc
        self.p_trail_arc = np.repeat(self.p_arc[:, None], TRAIL_ARCS, axis=1)
        self.p_trail_d0 = np.zeros((n, TRAIL_ARCS))
        self.group_ids: list[str] = []
        self.group_leader: list[int] = []
        self._goal_cache: dict[int, np.ndarray[Any, Any]] = {}
        self._goal_set: tuple[int, ...] = ()
        self._goal_tables: tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]] = (
            np.zeros(0, dtype="int64"),
            np.zeros((0, 0)),
        )
        if n == 0 or c.group_share == 0.0:
            return
        who = np.arange(n)
        starts = simrng.uniform(self.key, who, 0, PURPOSE_GROUP) < c.group_share
        sizes = lo + np.minimum(
            (simrng.uniform(self.key, who, 0, PURPOSE_GROUP_SIZE) * (hi - lo + 1)).astype("int64"),
            hi - lo,
        )
        i = 0
        while i < n:
            size = min(int(sizes[i]), n - i)
            if not starts[i] or size < 2:
                i += 1
                continue
            g = len(self.group_ids)
            self.group_ids.append(f"group-{g:04d}")
            self.group_leader.append(i)
            for slot in range(size):
                m = i + slot
                self.p_lead[m], self.p_group[m] = i, g
                if slot:
                    self.p_gap[m] = GAP_M + ROW_M * ((slot - 1) // 2)
                    self.p_lat[m] = LATERAL_M if slot % 2 else -LATERAL_M
            self.p_pace[i : i + size] = self.p_pace[i : i + size].min()
            i += size
        assert self.net is not None
        for lead in self.group_leader:  # start in formation, not scattered
            span = float(self.p_gap[self.p_lead == lead].max())
            self.p_pos[lead] = min(max(self.p_pos[lead], span), self.net.arc_len[self.p_arc[lead]])
            for member in np.flatnonzero((self.p_lead == lead) & (who != lead)):
                self.p_arc[member] = self.p_arc[lead]
                self.p_pos[member] = max(self.p_pos[lead] - self.p_gap[member], 0.0)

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
                    self._group_arrays(), self.net, cars, self._zebras,
                    key=self.key, tick=self.tick, dt=SIM_DT,
                    stops_per_min=self.config.stops_per_min, stop_s=self.config.stop_s,
                    assertive_s=self.config.assertive_s,
                )  # fmt: skip
            simstep.step_cars(
                self.s, self.v, self.waited, self._patience, self.factor,
                self._off, self._rxy, self._rhead, self._rprof, self._rrank, self._lens,
                ds=GRID_M, dt=SIM_DT, accel=tc.max_accel, comfort_brake=tc.comfort_brake,
                max_brake=tc.max_brake * 2.0, cell_m=self.config.cell_m, busy=self._busy(),
                avatar=self.avatar,
            )  # fmt: skip
            self.tick += 1
            h = hashlib.sha256(self._chain)
            h.update(self.tick.to_bytes(8, "little"))
            h.update(self.s.tobytes())
            h.update(self.v.tobytes())
            h.update(self.waited.tobytes())
            h.update(self.factor.tobytes())
            for name in PEOPLE_STATE:
                h.update(getattr(self, name).tobytes())
            h.update(self.avatar.tobytes())
            h.update(self.barriers.tobytes())
            self._chain = h.digest()

    def speed_factor(self, car: str, value: float) -> None:
        """Command: scale one car's free-road speed (1 normal, 0 hold it near a stop)."""
        if not 0.0 <= value <= 1.5:
            raise AgentError("speed factor must be between 0 and 1.5")
        try:
            self.factor[self.ids.index(car)] = value
        except ValueError:
            raise AgentError(f"no such car: {car}") from None

    def _group_arrays(self) -> dict[str, np.ndarray[Any, Any]]:
        """The group state the walking kernel reads and writes, with the distances to each goal."""
        active = tuple(sorted({int(g) for g in self.p_goal if g >= 0}))
        if active != self._goal_set:
            assert self.net is not None
            for node in active:
                if node not in self._goal_cache:
                    self._goal_cache[node] = self.net.distances_to(node)
            rows = [self._goal_cache[node] for node in active]
            self._goal_tables = (
                np.array(active, dtype="int64"),
                np.vstack(rows) if rows else np.zeros((0, len(self.net.node_xy))),
            )
            self._goal_set = active
        return {
            "lead": self.p_lead, "gap": self.p_gap, "dstart": self.p_dstart, "goal": self.p_goal,
            "trail_arc": self.p_trail_arc, "trail_d0": self.p_trail_d0,
            "goal_nodes": self._goal_tables[0], "goal_dist": self._goal_tables[1],
        }  # fmt: skip

    def group_goal(self, group: str, x: float, y: float) -> None:
        """Command: the group's leader heads for the footpath corner nearest ``(x, y)``, and the
        group stays there (members stay in formation behind). Another goal replaces it."""
        node = self.check_goal_point(group, x, y)
        self.p_goal[self._leader(group)] = node

    def check_person_goal(self, person: str, x: float, y: float) -> int:
        """The goal node for ``person`` at ``(x, y)``: like ``check_goal_point`` for one walker."""
        i = self.person_index(person)
        if not np.isfinite([x, y]).all():
            raise AgentError("a goal must be finite")
        assert self.net is not None
        node, away = self.net.nearest_node(x, y)
        if away > MAX_GOAL_M:
            raise AgentError(f"no footpath corner within {MAX_GOAL_M:g} m of ({x:g}, {y:g})")
        if not np.isfinite(self.net.distances_to(node)[self.net.arc_to[self.p_arc[i]]]):
            raise AgentError(f"{person} cannot walk to ({x:g}, {y:g}): no crossing is between them")
        return node

    def person_goal(self, person: str, x: float, y: float) -> None:
        """Command: one walker heads for the corner nearest ``(x, y)`` (see ``group_goal``)."""
        node = self.check_person_goal(person, x, y)
        self.p_goal[self.person_index(person)] = node

    def wait_person(self, person: str, seconds: float) -> None:
        """Command: a walker stands still for ``seconds`` (not on a crossing)."""
        i = self.person_index(person)
        if not 0.0 < seconds <= MAX_WAIT_S:
            raise AgentError(f"wait must be above 0 and at most {MAX_WAIT_S:g} s")
        assert self.net is not None
        if self.net.arc_kind[self.p_arc[i]] == walknet.CROSS:
            raise AgentError(f"{person} is on a crossing and cannot stop there")
        self.p_stop[i] = seconds

    def set_pace_pref(self, person: str, pref: float) -> None:
        """Command: a walker goes at ``pref`` times their own pace (a group goes as its leader)."""
        i = self.person_index(person)
        if not PREF_RANGE[0] <= pref <= PREF_RANGE[1]:
            raise AgentError(f"pace preference must be {PREF_RANGE[0]:g} to {PREF_RANGE[1]:g}")
        self.p_pref[i] = pref
        self._set_paces()

    def _set_paces(self) -> None:
        """Paces follow preferences (a group goes at its leader's, scaled)."""
        self.p_pace[:] = self.p_pace0 * self.p_pref

    def people_attributes(self) -> dict[str, list[str]]:
        """Each person's group ("" if alone) and role (leader, member or walker): track labels."""
        group = [self.group_ids[g] if g >= 0 else "" for g in self.p_group]
        role = [
            "walker" if lead < 0 else "leader" if lead == i else "member"
            for i, lead in enumerate(self.p_lead)
        ]
        return {"group": group, "role": role}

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

    def _busy(self) -> tuple[np.ndarray[Any, Any], ...] | None:
        """Everything cars stop short of right now: busy crossings and closed roads."""
        crossings = self._busy_crossings() if self.net is not None else None
        if not len(self.barriers):
            return crossings
        closed = tuple(np.ascontiguousarray(self.barriers[:, j]) for j in range(6))
        if crossings is None:
            return closed
        return tuple(np.concatenate([a, b]) for a, b in zip(crossings, closed, strict=True))

    def _nearest_road(self, x: float, y: float) -> tuple[np.ndarray[Any, Any], float, float]:
        """The closest point of any road to ``(x, y)``: ``(point and tangent, distance, width)``."""
        best: tuple[float, np.ndarray[Any, Any], float] | None = None
        for e in self._graph.edges:
            a, b = e.coords[:-1], e.coords[1:]
            d = b - a
            length2 = np.maximum((d * d).sum(axis=1), 1e-12)
            w = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / length2, 0.0, 1.0)
            p = a + d * w[:, None]
            dist = hypot(p[:, 0] - x, p[:, 1] - y)
            k = int(np.argmin(dist))
            if best is None or dist[k] < best[0]:
                t = d[k] / np.sqrt(length2[k])
                best = (float(dist[k]), np.array([p[k, 0], p[k, 1], t[0], t[1]]), e.width_m)
        if best is None:
            raise AgentError("the world has no roads")
        return best[1], best[0], best[2]

    def road_point_near(self, x: float, y: float) -> tuple[float, float]:
        """The point of a road closest to ``(x, y)``, however far."""
        at = self._nearest_road(x, y)[0]
        return float(at[0]), float(at[1])

    def _leader(self, group: str) -> int:
        try:
            return self.group_leader[self.group_ids.index(group)]
        except ValueError:
            raise AgentError(f"no such group: {group}") from None

    def person_index(self, person: str) -> int:
        """The index of a person who walks on their own (alone or a group's leader)."""
        try:
            i = self.people_ids.index(person)
        except ValueError:
            raise AgentError(f"no such person: {person}") from None
        if self.p_lead[i] >= 0 and self.p_lead[i] != i:
            raise AgentError(f"{person} follows {self.people_ids[self.p_lead[i]]}: ask the leader")
        return i

    def corner_near(self, group: str, x: float, y: float) -> tuple[float, float]:
        """The footpath corner closest to ``(x, y)`` that ``group`` can walk to, however far."""
        if self.net is None:
            raise AgentError("there are no people")
        here = int(self.net.arc_to[self.p_arc[self._leader(group)]])
        reach = np.flatnonzero(np.isfinite(self.net.distances_to(here)))
        xy = self.net.node_xy[reach]
        node = reach[int(np.argmin(hypot(xy[:, 0] - x, xy[:, 1] - y)))]
        return float(self.net.node_xy[node][0]), float(self.net.node_xy[node][1])

    def check_closure_point(self, x: float, y: float) -> None:
        """Raise ``AgentError`` unless a road lies within ``MAX_CLOSE_M`` of ``(x, y)``."""
        if not np.isfinite([x, y]).all():
            raise AgentError("a closure point must be finite")
        away = self._nearest_road(x, y)[1]
        if away > MAX_CLOSE_M:
            raise AgentError(f"no road within {MAX_CLOSE_M:g} m of ({x:g}, {y:g})")

    def check_goal_point(self, group: str, x: float, y: float) -> int:
        """The goal node for ``group`` at ``(x, y)``, or ``AgentError`` if there is none: a footpath
        corner within ``MAX_GOAL_M``, that the group can walk to (roads cut the footpaths; only
        zebras join the two sides)."""
        if not np.isfinite([x, y]).all():
            raise AgentError("a goal must be finite")
        leader = self._leader(group)
        if self.net is None:
            raise AgentError("there are no people")
        node, away = self.net.nearest_node(x, y)
        if away > MAX_GOAL_M:
            raise AgentError(f"no footpath corner within {MAX_GOAL_M:g} m of ({x:g}, {y:g})")
        if not np.isfinite(self.net.distances_to(node)[self.net.arc_to[self.p_arc[leader]]]):
            raise AgentError(
                f"{group} cannot walk to ({x:g}, {y:g}): a road with no crossing is between them"
            )
        return node

    def close_road(self, x: float, y: float) -> None:
        """Command: close the road nearest ``(x, y)`` across its width, at its nearest point.

        Cars stop short of the barrier from either side (cars already past it carry on); people
        are not affected. Within ``MAX_CLOSE_M`` of a road, and not on an existing closure.
        """
        if not np.isfinite([x, y]).all():
            raise AgentError("a closure point must be finite")
        at, away, width = self._nearest_road(x, y)
        if away > MAX_CLOSE_M:
            raise AgentError(f"no road within {MAX_CLOSE_M:g} m of ({x:g}, {y:g})")
        if len(self.barriers) and hypot(*(self.barriers[:, :2] - at[:2]).T).min() < 2.0:
            raise AgentError(f"the road near ({x:g}, {y:g}) is already closed")
        row = np.array([[at[0], at[1], at[2], at[3], width / 2.0 + 0.5, 0.0]])
        self.barriers = np.vstack([self.barriers, row])

    def open_road(self, x: float, y: float) -> None:
        """Command: reopen the closure nearest ``(x, y)`` (within ``MAX_CLOSE_M``)."""
        if not np.isfinite([x, y]).all():
            raise AgentError("a closure point must be finite")
        if not len(self.barriers):
            raise AgentError("no road is closed")
        d = hypot(self.barriers[:, 0] - x, self.barriers[:, 1] - y)
        k = int(np.argmin(d))
        if d[k] > MAX_CLOSE_M:
            raise AgentError(f"no closure within {MAX_CLOSE_M:g} m of ({x:g}, {y:g})")
        self.barriers = np.delete(self.barriers, k, axis=0)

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
        head = atan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0])
        lead = np.where(self.p_lead >= 0, self.p_lead, np.arange(n))  # a member goes as they go
        halted = (self.p_stop[lead] > 0.0) | (self.p_next[lead] >= 0) | (self.p_goal[lead] == -2)
        speed = np.where(halted, 0.0, self.p_pace)
        assert xy.shape == (n, 2)
        x = xy[:, 0] - np.sin(head) * self.p_lat  # formation: beside the path, to its left
        y = xy[:, 1] + np.cos(head) * self.p_lat
        return {"x": x, "y": y, "heading": head, "speed": speed}

    def checkpoint(self) -> dict[str, Any]:
        """What changes as a run goes on; routes are rebuilt from ``(graph, seed, config)``."""
        return {
            "tick": self.tick,
            "chain": self._chain,
            "s": self.s.copy(),
            "v": self.v.copy(),
            "waited": self.waited.copy(),
            "factor": self.factor.copy(),
            **{name: getattr(self, name).copy() for name in PEOPLE_STATE},
            "avatar": self.avatar.copy(),
            "barriers": self.barriers.copy(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        if len(state["s"]) != len(self.ids) or len(state["p_arc"]) != len(self.people_ids):
            raise AgentError("checkpoint is from a world with a different number of cars or people")
        self.tick, self._chain = int(state["tick"]), bytes(state["chain"])
        self.s[:], self.v[:], self.waited[:] = state["s"], state["v"], state["waited"]
        self.factor[:] = state["factor"]
        for name in PEOPLE_STATE:
            getattr(self, name)[:] = state[name]
        self._goal_set = ()  # the goal tables follow ``p_goal``
        self._set_paces()
        self.avatar = np.array(state["avatar"], dtype="float64").reshape(-1, 4)
        self.barriers = np.array(state["barriers"], dtype="float64").reshape(-1, 6)


__all__ = ["PURPOSE_PATIENCE", "SimConfig", "World", "run_key"]
