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


@njit(cache=True)
def _step(  # noqa: PLR0913
    arc: np.ndarray[Any, Any],
    pos: np.ndarray[Any, Any],
    stop_left: np.ndarray[Any, Any],
    pace: np.ndarray[Any, Any],
    arc_to: np.ndarray[Any, Any],
    arc_rev: np.ndarray[Any, Any],
    arc_kind: np.ndarray[Any, Any],
    arc_len: np.ndarray[Any, Any],
    out_off: np.ndarray[Any, Any],
    out_arc: np.ndarray[Any, Any],
    key: Any,
    tick: Any,
    dt: float,
    stop_p: float,
    stop_lo: float,
    stop_hi: float,
) -> None:
    for i in range(len(arc)):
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
            for k in range(first, last):
                if out_arc[k] != arc_rev[a]:
                    if pick == 0:
                        arc[i] = out_arc[k]
                        break
                    pick -= 1
        pos[i] = min(pos[i], arc_len[arc[i]])


def step_people(
    arc: np.ndarray[Any, Any],
    pos: np.ndarray[Any, Any],
    stop_left: np.ndarray[Any, Any],
    pace: np.ndarray[Any, Any],
    net: Any,
    *,
    key: int,
    tick: int,
    dt: float,
    stops_per_min: float,
    stop_s: tuple[float, float],
) -> None:
    """Advance every person by ``dt``; ``net`` is a ``walknet.WalkNet``."""
    if len(arc) == 0:
        return
    if dt <= 0 or stops_per_min < 0 or stop_s[0] < 0 or stop_s[1] < stop_s[0]:
        raise ValueError("dt must be positive, stops_per_min and stop_s sensible")
    _step(
        arc, pos, stop_left, pace, net.arc_to, net.arc_rev, net.arc_kind, net.arc_len,
        net.out_off, net.out_arc, np.uint64(key), np.uint64(tick), dt,
        stops_per_min / 60.0 * dt, stop_s[0], stop_s[1],
    )  # fmt: skip


__all__ = ["step_people"]
