"""One fixed step of every person on the walking network (FRK-185, ADR-0016).

Arrays in, state updated in place. A person walks along an arc at their own pace, sometimes stops,
and at the end of an arc takes one of the arcs leaving that node, never straight back unless it is
the only way (a dead end). Every random choice is a hash of ``(key, person, tick, purpose)``
(``simrng``), so the step does not depend on the order or number of people. Single thread.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from fraktal.kernels.simrng import PURPOSE_ROUTE, PURPOSE_STOP, PURPOSE_STOP_LEN, unit

CROSS_KIND = 2  # walknet.CROSS: nobody stops in the middle of a road


CAR_LENGTH = 4.5


@njit(cache=True)
def _clear(
    k: int,
    hard: bool,
    cx: np.ndarray[Any, Any],
    cy: np.ndarray[Any, Any],
    chead: np.ndarray[Any, Any],
    cv: np.ndarray[Any, Any],
    zx: np.ndarray[Any, Any],
    zy: np.ndarray[Any, Any],
    ztx: np.ndarray[Any, Any],
    zty: np.ndarray[Any, Any],
    zhalf: np.ndarray[Any, Any],
    zdepth: np.ndarray[Any, Any],
) -> bool:
    """Whether it is safe to step onto crossing ``k``: no car that could not stop for a person.

    A moving car is a threat inside the distance it needs to stop comfortably (``hard`` is the
    distance it needs at full braking: a person who has waited long enough steps out once a car
    can still stop). A car on the stripes is always a threat, a stopped car before them is not.
    """
    for j in range(len(cx)):
        fx, fy = np.cos(chead[j]), np.sin(chead[j])
        if abs(fx * ztx[k] + fy * zty[k]) < 0.8:
            continue  # driving along another road
        dx, dy = zx[k] - cx[j], zy[k] - cy[j]
        if abs(dx * fy - dy * fx) > zhalf[k] + 1.5:
            continue
        along = dx * fx + dy * fy
        v = cv[j]
        if along < -(zdepth[k] / 2.0 + CAR_LENGTH):
            continue  # already past
        if along < zdepth[k] / 2.0 + CAR_LENGTH / 2.0:
            return False  # on the stripes
        if v < 0.5:
            continue
        reach = v * 0.5 + v * v / 10.0 + 4.0 if hard else v * 2.0 + v * v / 6.0 + 4.0
        if along < reach:
            return False
    return True


@njit(cache=True)
def _step(  # noqa: PLR0913, PLR0915
    arc: np.ndarray[Any, Any],
    pos: np.ndarray[Any, Any],
    stop_left: np.ndarray[Any, Any],
    pace: np.ndarray[Any, Any],
    nxt: np.ndarray[Any, Any],
    wait: np.ndarray[Any, Any],
    arc_to: np.ndarray[Any, Any],
    arc_rev: np.ndarray[Any, Any],
    arc_kind: np.ndarray[Any, Any],
    arc_cross: np.ndarray[Any, Any],
    arc_len: np.ndarray[Any, Any],
    out_off: np.ndarray[Any, Any],
    out_arc: np.ndarray[Any, Any],
    cx: np.ndarray[Any, Any],
    cy: np.ndarray[Any, Any],
    chead: np.ndarray[Any, Any],
    cv: np.ndarray[Any, Any],
    zx: np.ndarray[Any, Any],
    zy: np.ndarray[Any, Any],
    ztx: np.ndarray[Any, Any],
    zty: np.ndarray[Any, Any],
    zhalf: np.ndarray[Any, Any],
    zdepth: np.ndarray[Any, Any],
    key: Any,
    tick: Any,
    dt: float,
    stop_p: float,
    stop_lo: float,
    stop_hi: float,
    assertive_s: float,
) -> None:
    for i in range(len(arc)):
        if nxt[i] >= 0:  # standing at the kerb, waiting for a gap
            k = arc_cross[nxt[i]]
            hard = wait[i] >= assertive_s
            if _clear(k, hard, cx, cy, chead, cv, zx, zy, ztx, zty, zhalf, zdepth):
                arc[i], pos[i], nxt[i], wait[i] = nxt[i], 0.0, -1, 0.0
            else:
                wait[i] += dt
            continue
        if stop_left[i] > 0.0:
            stop_left[i] = max(stop_left[i] - dt, 0.0)
            continue
        if arc_kind[arc[i]] != CROSS_KIND and unit(key, np.uint64(i), tick, PURPOSE_STOP) < stop_p:
            stop_left[i] = stop_lo + (stop_hi - stop_lo) * unit(
                key, np.uint64(i), tick, PURPOSE_STOP_LEN
            )
            continue
        pos[i] += pace[i] * dt
        for _ in range(8):  # a short arc can be passed in one step; never loop for ever
            a = arc[i]
            if pos[i] < arc_len[a]:
                break
            pos[i] -= arc_len[a]
            node = arc_to[a]
            first, last = out_off[node], out_off[node + 1]
            count = 0
            for k in range(first, last):
                if out_arc[k] != arc_rev[a]:
                    count += 1
            if count == 0:  # a dead end: the only way is back
                arc[i] = arc_rev[a]
                continue
            pick = min(int(unit(key, np.uint64(i), tick, PURPOSE_ROUTE) * count), count - 1)
            chosen = -1
            for k in range(first, last):
                if out_arc[k] != arc_rev[a]:
                    if pick == 0:
                        chosen = out_arc[k]
                        break
                    pick -= 1
            if arc_kind[chosen] == CROSS_KIND and not _clear(
                arc_cross[chosen], False, cx, cy, chead, cv, zx, zy, ztx, zty, zhalf, zdepth
            ):
                nxt[i], wait[i], pos[i] = chosen, 0.0, arc_len[a]  # wait at the end of this arc
                break
            arc[i] = chosen
        pos[i] = min(pos[i], arc_len[arc[i]])


def step_people(
    arc: np.ndarray[Any, Any],
    pos: np.ndarray[Any, Any],
    stop_left: np.ndarray[Any, Any],
    pace: np.ndarray[Any, Any],
    nxt: np.ndarray[Any, Any],
    wait: np.ndarray[Any, Any],
    net: Any,
    cars: tuple[np.ndarray[Any, Any], ...],
    zebras: tuple[np.ndarray[Any, Any], ...],
    *,
    key: int,
    tick: int,
    dt: float,
    stops_per_min: float,
    stop_s: tuple[float, float],
    assertive_s: float = 8.0,
) -> None:
    """Advance every person by ``dt``; ``net`` is a ``walknet.WalkNet``.

    ``cars`` is ``(x, y, heading, speed)`` of every car now; ``zebras`` is ``(x, y, tx, ty,
    half_width, depth)`` of every crossing. A person about to step onto a crossing waits at the kerb
    until no car is too close to stop (``nxt`` is the crossing arc they are waiting to take, -1 if
    none, and ``wait`` how long they have waited), and steps out in a smaller gap once they have
    waited ``assertive_s``.
    """
    if len(arc) == 0:
        return
    if dt <= 0 or stops_per_min < 0 or stop_s[0] < 0 or stop_s[1] < stop_s[0]:
        raise ValueError("dt must be positive, stops_per_min and stop_s sensible")
    cx, cy, chead, cv = cars
    zx, zy, ztx, zty, zhalf, zdepth = zebras
    _step(
        arc, pos, stop_left, pace, nxt, wait, net.arc_to, net.arc_rev, net.arc_kind,
        net.arc_cross, net.arc_len, net.out_off, net.out_arc, cx, cy, chead, cv,
        zx, zy, ztx, zty, zhalf, zdepth, np.uint64(key), np.uint64(tick), dt,
        stops_per_min / 60.0 * dt, stop_s[0], stop_s[1], assertive_s,
    )  # fmt: skip


__all__ = ["step_people"]
