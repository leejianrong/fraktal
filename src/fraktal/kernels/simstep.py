"""One fixed step of every car: follow the car ahead, give way where paths cross (ADR-0016).

Arrays in, state updated in place. This is the rule of ``traffic.simulate_interacting`` (the
Intelligent Driver Model plus a one-way give-way test) moved to a step that can be called one tick
at a time, with a uniform-grid neighbour search in place of the all-pairs matrices, so the cost
grows with the number of nearby cars rather than the square of all of them.

Routes are stored flat: car ``i`` owns rows ``off[i]:off[i+1]`` of ``rxy``, ``rhead``, ``rprof`` and
``rrank``, one row a ``ds`` metres. Cars are visited in index order and ties go to the lower index,
so a step does not depend on memory layout. Single thread, no fastmath.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit


@njit(cache=True)
def _hypot(x: float, y: float) -> float:
    """``sqrt(x*x + y*y)``, not the C library's ``hypot``, whose last bit varies (see detmath)."""
    return float(np.sqrt(x * x + y * y))


@njit(cache=True)
def _positions(
    s: np.ndarray[Any, Any],
    off: np.ndarray[Any, Any],
    rxy: np.ndarray[Any, Any],
    rhead: np.ndarray[Any, Any],
    lens: np.ndarray[Any, Any],
    ds: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Where each car is: x, y, heading (unwrapped) and the route cell it is in."""
    n = len(s)
    px, py, head = np.empty(n), np.empty(n), np.empty(n)
    cell = np.empty(n, dtype=np.int64)
    for i in range(n):
        last = max(int(lens[i] / ds) - 1, 0)
        c = min(int(s[i] / ds), max(last - 1, 0))
        w = min(max(s[i] / ds - c, 0.0), 1.0)
        a = off[i] + c
        b = off[i] + min(c + 1, last)
        px[i] = rxy[a, 0] * (1 - w) + rxy[b, 0] * w
        py[i] = rxy[a, 1] * (1 - w) + rxy[b, 1] * w
        head[i] = rhead[a] * (1 - w) + rhead[b] * w
        cell[i] = c
    return px, py, head, cell


def car_positions(
    s: np.ndarray[Any, Any],
    off: np.ndarray[Any, Any],
    rxy: np.ndarray[Any, Any],
    rhead: np.ndarray[Any, Any],
    lens: np.ndarray[Any, Any],
    ds: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """x, y and heading (radians anticlockwise from east, unwrapped) of every car."""
    if len(s) == 0:
        z = np.zeros(0)
        return z, z.copy(), z.copy()
    px, py, head, _ = _positions(s, off, rxy, rhead, lens, ds)
    return px, py, head


@njit(cache=True)
def _step(  # noqa: PLR0913, PLR0915
    s: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    waited: np.ndarray[Any, Any],
    patience: np.ndarray[Any, Any],
    factor: np.ndarray[Any, Any],
    off: np.ndarray[Any, Any],
    rxy: np.ndarray[Any, Any],
    rhead: np.ndarray[Any, Any],
    rprof: np.ndarray[Any, Any],
    rrank: np.ndarray[Any, Any],
    lens: np.ndarray[Any, Any],
    ds: float,
    dt: float,
    accel: float,
    comfort_brake: float,
    max_brake: float,
    time_gap: float,
    min_gap: float,
    car_length: float,
    horizon: float,
    conflict_radius: float,
    conflict_time: float,
    stop_margin: float,
    cell_m: float,
    bx: np.ndarray[Any, Any],
    by: np.ndarray[Any, Any],
    btx: np.ndarray[Any, Any],
    bty: np.ndarray[Any, Any],
    bhalf: np.ndarray[Any, Any],
    bdepth: np.ndarray[Any, Any],
    avatar: np.ndarray[Any, Any],
) -> None:
    n = len(s)
    total = n + len(avatar)  # the avatars, driven from outside, are neighbours after the cars
    car_x, car_y, car_head, cell = _positions(s, off, rxy, rhead, lens, ds)
    px, py, head = np.empty(total), np.empty(total), np.empty(total)
    speed, rank = np.empty(total), np.empty(total)
    for i in range(n):
        px[i], py[i], head[i], speed[i] = car_x[i], car_y[i], car_head[i], v[i]
        rank[i] = rrank[off[i] + cell[i]]
    for a in range(len(avatar)):
        px[n + a], py[n + a], head[n + a], speed[n + a] = (
            avatar[a, 0],
            avatar[a, 1],
            avatar[a, 2],
            avatar[a, 3],
        )
        rank[n + a] = 9.0  # a person at the wheel goes first
    fx = np.cos(head)
    fy = np.sin(head)
    # uniform grid, counting sort: cars stay in index order inside a cell
    x0, y0 = px.min(), py.min()
    size = max(cell_m, max(px.max() - x0, py.max() - y0) / 1024.0)
    gx = int((px.max() - x0) / size) + 1
    gy = int((py.max() - y0) / size) + 1
    where = np.empty(total, dtype=np.int64)
    start = np.zeros(gx * gy + 1, dtype=np.int64)
    for i in range(total):
        where[i] = int((py[i] - y0) / size) * gx + int((px[i] - x0) / size)
        start[where[i] + 1] += 1
    for k in range(gx * gy):
        start[k + 1] += start[k]
    fill = start[:-1].copy()
    order = np.empty(total, dtype=np.int64)
    for i in range(total):
        order[fill[where[i]]] = i
        fill[where[i]] += 1
    acc = np.empty(n)
    for i in range(n):
        cxi = where[i] % gx
        cyi = where[i] // gx
        best = np.inf
        best_j = -1
        best_lead = 0.0
        for yy in range(max(cyi - 1, 0), min(cyi + 2, gy)):
            for xx in range(max(cxi - 1, 0), min(cxi + 2, gx)):
                k = yy * gx + xx
                for m in range(start[k], start[k + 1]):
                    j = order[m]
                    if j == i:
                        continue
                    dx = px[j] - px[i]
                    dy = py[j] - py[i]
                    along = dx * fx[i] + dy * fy[i]
                    across = abs(dx * fy[i] - dy * fx[i])
                    cosine = np.cos(head[j] - head[i])
                    in_lane = (
                        cosine > 0.5
                        and along > 0.0
                        and along < horizon
                        and across < 2.0 + 0.08 * along
                    )
                    if in_lane and (-(dx * fx[j] + dy * fy[j])) > 0.0 and j > i:
                        in_lane = False  # two cars cannot lead each other: the lower index leads
                    gap = along - car_length if in_lane else np.inf
                    lead_v = speed[j]
                    if not in_lane:
                        rvx = fx[j] * speed[j] - fx[i] * v[i]
                        rvy = fy[j] * speed[j] - fy[i] * v[i]
                        speed2 = rvx * rvx + rvy * rvy + 1e-9
                        tca = min(max(-(dx * rvx + dy * rvy) / speed2, 0.0), conflict_time)
                        closest = _hypot(dx + rvx * tca, dy + rvy * tca)
                        if cosine > -0.87 and closest < conflict_radius and along > -1.0:
                            wins = rank[j] > rank[i] or (rank[j] == rank[i] and j < i)
                            if wins and waited[i] < patience[i]:
                                gap_cross = _hypot(dx, dy) - conflict_radius - stop_margin
                                if gap_cross < gap:
                                    gap = gap_cross
                                    lead_v = 0.0
                    if gap < best or (gap == best and j < best_j):
                        best, best_j, best_lead = gap, j, lead_v
        for m in range(len(bx)):  # a person is on this crossing: stop at its line
            dx = bx[m] - px[i]
            dy = by[m] - py[i]
            along = dx * fx[i] + dy * fy[i]
            lateral = abs(dx * fy[i] - dy * fx[i])
            if abs(fx[i] * btx[m] + fy[i] * bty[m]) < 0.8 or lateral > bhalf[m]:
                continue  # not driving along this road, or in a lane that does not meet it
            line = along - bdepth[m] / 2.0 - 0.5 - car_length / 2.0  # gap from the bumper
            if line > -0.5 and line < horizon and line < best:
                best, best_lead = line, 0.0  # already over the stripes: carry on and clear them
        g = max(best, 0.05)
        ahead = rprof[off[i] + min(cell[i] + 1, max(int(lens[i] / ds) - 1, 0))]
        wanted = max(ahead * factor[i], 0.1)
        free = 1.0 - (v[i] / wanted) ** 4
        if np.isfinite(best):
            dv = v[i] - best_lead
            star = min_gap + v[i] * time_gap + v[i] * dv / (2.0 * np.sqrt(accel * comfort_brake))
            acc[i] = accel * (free - (max(star, 0.0) / g) ** 2)
        else:
            acc[i] = accel * free
    for i in range(n):
        v[i] = max(v[i] + min(max(acc[i], -max_brake), accel) * dt, 0.0)
        waited[i] = waited[i] + dt if v[i] < 1.0 else max(waited[i] - dt, 0.0)
        s[i] = min(s[i] + v[i] * dt, lens[i] - 1e-6)


def step_cars(
    s: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    waited: np.ndarray[Any, Any],
    patience: np.ndarray[Any, Any],
    factor: np.ndarray[Any, Any],
    off: np.ndarray[Any, Any],
    rxy: np.ndarray[Any, Any],
    rhead: np.ndarray[Any, Any],
    rprof: np.ndarray[Any, Any],
    rrank: np.ndarray[Any, Any],
    lens: np.ndarray[Any, Any],
    *,
    ds: float,
    dt: float,
    accel: float,
    comfort_brake: float,
    max_brake: float,
    time_gap: float = 1.2,
    min_gap: float = 2.0,
    car_length: float = 4.5,
    horizon: float = 80.0,
    conflict_radius: float = 4.0,
    conflict_time: float = 5.0,
    stop_margin: float = 2.0,
    cell_m: float = 150.0,
    busy: tuple[np.ndarray[Any, Any], ...] | None = None,
    avatar: np.ndarray[Any, Any] | None = None,
) -> None:
    """Advance every car by ``dt``, updating ``s`` (metres along the route), ``v`` and ``waited``.

    ``busy`` is ``(x, y, tx, ty, half_width, depth)`` of each crossing someone is standing on; cars
    driving along that road stop at its line. ``None`` means no one is crossing anywhere.

    ``avatar`` is ``(k, 4)``: x, y, heading and speed of cars driven from outside (a player), which
    the cars follow and give way to like any car but that has priority over them.

    ``factor`` scales each car's free-road speed (1 normal, 0 holds it near a stop); it is how a
    command slows or holds a car.

    ``cell_m`` must be at least ``conflict_radius`` plus twice the top speed times ``conflict_time``
    (about 130 m for 12.6 m/s cars) and at least ``horizon``, or a far car that matters is missed.
    """
    n = len(s)
    if n == 0:
        return
    if len(off) != n + 1 or min(len(v), len(waited), len(patience), len(factor), len(lens)) != n:
        raise ValueError(
            "s, v, waited, patience, factor and lens need one entry per car; off one more"
        )
    if min(accel, comfort_brake, max_brake, dt, time_gap, car_length, ds, cell_m) <= 0:
        raise ValueError("accel, brakes, dt, ds, cell_m, time_gap and car_length must be positive")
    bx, by, btx, bty, bhalf, bdepth = busy or tuple(np.zeros(0) for _ in range(6))
    drivers = np.zeros((0, 4)) if avatar is None else np.ascontiguousarray(avatar, dtype="float64")
    _step(
        s, v, waited, patience, factor, off, rxy, rhead, rprof, rrank, lens, ds, dt, accel,
        comfort_brake, max_brake, time_gap, min_gap, car_length, horizon, conflict_radius,
        conflict_time, stop_margin, cell_m, bx, by, btx, bty, bhalf, bdepth, drivers,
    )  # fmt: skip


__all__ = ["step_cars"]
