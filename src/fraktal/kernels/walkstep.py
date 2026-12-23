"""One fixed step of every person on the walking network (FRK-185, ADR-0016).

Arrays in, state updated in place. A person walks along an arc at their own pace, sometimes stops,
and at the end of an arc takes one of the arcs leaving that node, never straight back unless it is
the only way (a dead end). Every random choice is a hash of ``(key, person, tick, purpose)``
(``simrng``), so the step does not depend on the order or number of people. Single thread.

Groups (FRK-199): a *leader* walks as above, but with a goal node it takes the arc that is shortest
to it, and stops on arriving. A *member* does not walk at all: each step it is put where its leader
was ``gap`` metres of path ago, read from the leader's trail (the last arcs it entered and the
distance walked at each entry). So a group keeps its formation round corners and over crossings, and
waits where the leader waits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from fraktal.kernels.simrng import PURPOSE_ROUTE, PURPOSE_STOP, PURPOSE_STOP_LEN, unit

CROSS_KIND = 2  # walknet.CROSS: nobody stops in the middle of a road


CAR_LENGTH = 4.5
GOAL_REACHED = -2  # ``goal`` of a leader that has arrived


@njit(cache=True)
def _enter(
    i: int,
    new_arc: int,
    arc: np.ndarray[Any, Any],
    dstart: np.ndarray[Any, Any],
    arc_len: np.ndarray[Any, Any],
    lead: np.ndarray[Any, Any],
    trail_arc: np.ndarray[Any, Any],
    trail_d0: np.ndarray[Any, Any],
) -> None:
    """Person ``i`` steps onto ``new_arc``; a leader adds it to their trail."""
    dstart[i] += arc_len[arc[i]]
    arc[i] = new_arc
    if lead[i] == i:
        last = trail_arc.shape[1] - 1
        for k in range(last):
            trail_arc[i, k] = trail_arc[i, k + 1]
            trail_d0[i, k] = trail_d0[i, k + 1]
        trail_arc[i, last] = new_arc
        trail_d0[i, last] = dstart[i]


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
    lead: np.ndarray[Any, Any],
    gap: np.ndarray[Any, Any],
    dstart: np.ndarray[Any, Any],
    goal: np.ndarray[Any, Any],
    trail_arc: np.ndarray[Any, Any],
    trail_d0: np.ndarray[Any, Any],
    goal_nodes: np.ndarray[Any, Any],
    goal_dist: np.ndarray[Any, Any],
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
        if lead[i] >= 0 and lead[i] != i:
            continue  # a member of a group: placed behind their leader below
        if goal[i] == GOAL_REACHED:
            continue  # arrived, and staying
        if nxt[i] >= 0:  # standing at the kerb, waiting for a gap
            k = arc_cross[nxt[i]]
            hard = wait[i] >= assertive_s
            if _clear(k, hard, cx, cy, chead, cv, zx, zy, ztx, zty, zhalf, zdepth):
                _enter(i, nxt[i], arc, dstart, arc_len, lead, trail_arc, trail_d0)
                pos[i], nxt[i], wait[i] = 0.0, -1, 0.0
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
            if goal[i] >= 0 and goal[i] == node:  # arrived: stand at the end of this arc
                goal[i], pos[i] = GOAL_REACHED, arc_len[a]
                break
            first, last = out_off[node], out_off[node + 1]
            count = 0
            for k in range(first, last):
                if out_arc[k] != arc_rev[a]:
                    count += 1
            if count == 0:  # a dead end: the only way is back
                _enter(i, arc_rev[a], arc, dstart, arc_len, lead, trail_arc, trail_d0)
                continue
            chosen = -1
            if goal[i] >= 0:  # the arc that is shortest to the goal, if it can be reached
                row = 0
                for r in range(len(goal_nodes)):
                    if goal_nodes[r] == goal[i]:
                        row = r
                best = np.inf
                for k in range(first, last):
                    if out_arc[k] != arc_rev[a]:
                        way = arc_len[out_arc[k]] + goal_dist[row, arc_to[out_arc[k]]]
                        if way < best:
                            best, chosen = way, out_arc[k]
            if chosen < 0:
                pick = min(int(unit(key, np.uint64(i), tick, PURPOSE_ROUTE) * count), count - 1)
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
            _enter(i, chosen, arc, dstart, arc_len, lead, trail_arc, trail_d0)
        pos[i] = min(pos[i], arc_len[arc[i]])
    for i in range(len(arc)):  # members: where their leader was ``gap`` metres of path ago
        leader = lead[i]
        if leader < 0 or leader == i:
            continue
        behind = dstart[leader] + pos[leader] - gap[i]
        k = trail_arc.shape[1] - 1
        while k > 0 and trail_d0[leader, k] > behind:
            k -= 1
        arc[i] = trail_arc[leader, k]
        pos[i] = min(max(behind - trail_d0[leader, k], 0.0), arc_len[arc[i]])
        stop_left[i], nxt[i], wait[i] = 0.0, -1, 0.0


def step_people(
    arc: np.ndarray[Any, Any],
    pos: np.ndarray[Any, Any],
    stop_left: np.ndarray[Any, Any],
    pace: np.ndarray[Any, Any],
    nxt: np.ndarray[Any, Any],
    wait: np.ndarray[Any, Any],
    groups: dict[str, np.ndarray[Any, Any]],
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

    ``groups`` holds ``lead`` (a leader's own index for a leader, their leader's for a member, -1
    for someone alone), ``gap`` (a member's metres behind the leader), ``dstart`` (distance walked
    when each person entered their arc), ``goal`` (a leader's goal node, -1 none, -2 arrived),
    ``trail_arc`` and ``trail_d0`` (a leader's last arcs and the distance at each entry),
    ``goal_nodes`` and ``goal_dist`` (rows of distances to each goal node from every node).
    """
    if len(arc) == 0:
        return
    if dt <= 0 or stops_per_min < 0 or stop_s[0] < 0 or stop_s[1] < stop_s[0]:
        raise ValueError("dt must be positive, stops_per_min and stop_s sensible")
    cx, cy, chead, cv = cars
    zx, zy, ztx, zty, zhalf, zdepth = zebras
    _step(
        arc, pos, stop_left, pace, nxt, wait, groups["lead"], groups["gap"], groups["dstart"],
        groups["goal"], groups["trail_arc"], groups["trail_d0"], groups["goal_nodes"],
        groups["goal_dist"], net.arc_to, net.arc_rev, net.arc_kind,
        net.arc_cross, net.arc_len, net.out_off, net.out_arc, cx, cy, chead, cv,
        zx, zy, ztx, zty, zhalf, zdepth, np.uint64(key), np.uint64(tick), dt,
        stops_per_min / 60.0 * dt, stop_s[0], stop_s[1], assertive_s,
    )  # fmt: skip


__all__ = ["step_people"]
