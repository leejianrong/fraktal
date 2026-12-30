"""Where people can walk: verges, corners and the painted crossings (FRK-185).

The network is built from the car junction graph. Each road has a footpath on each side. A footpath
stops short of a junction, where the path goes round the corner to the next road's footpath.
The only way from one side of a road to the other is a *cross* arc at a painted crossing
(``markings.zebra_crossings``): so a person on this network can cross a road only on the stripes.

Arcs are directed polylines sampled every ``STEP_M``, stored flat (CSR) for the numba step. Nodes
join arcs; a dead end has one arc back, so a person turns round there.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import substring

from fraktal.agents import Graph, verge
from fraktal.kernels.detmath import atan2, hypot
from fraktal.markings import Zebra

STEP_M = 1.0
WALK, CORNER, CROSS = 0, 1, 2  # arc kinds
MIN_ARC_M = 0.5


@dataclass(frozen=True)
class WalkNet:
    node_xy: np.ndarray[Any, Any]  # (M, 2)
    arc_to: np.ndarray[Any, Any]  # (A,) node an arc ends at
    arc_rev: np.ndarray[Any, Any]  # (A,) the same arc the other way
    arc_kind: np.ndarray[Any, Any]  # (A,) WALK, CORNER or CROSS
    arc_cross: np.ndarray[Any, Any]  # (A,) index into the crossings for CROSS arcs, else -1
    arc_len: np.ndarray[Any, Any]  # (A,) metres
    arc_off: np.ndarray[Any, Any]  # (A+1,) first row of each arc in ``pts``
    pts: np.ndarray[Any, Any]  # (P, 2) every arc sampled every STEP_M (and its last point)
    out_off: np.ndarray[Any, Any]  # (M+1,) arcs leaving each node: out_arc[out_off[n]:out_off[n+1]]
    out_arc: np.ndarray[Any, Any]

    @property
    def n_arcs(self) -> int:
        return len(self.arc_to)

    def arc_points(self, arc: int) -> np.ndarray[Any, Any]:
        return self.pts[self.arc_off[arc] : self.arc_off[arc + 1]]

    def nearest_node(self, x: float, y: float) -> tuple[int, float]:
        """The node closest to ``(x, y)`` and its distance in metres (ties: the lower index)."""
        d = hypot(self.node_xy[:, 0] - x, self.node_xy[:, 1] - y)
        k = int(np.argmin(d))
        return k, float(d[k])

    def distances_to(self, goal: int) -> np.ndarray[Any, Any]:
        """Walking distance from every node to ``goal`` (inf where there is no way).

        Arcs come in opposite pairs of equal length, so this is a search outward from ``goal``.
        """
        dist = np.full(len(self.node_xy), np.inf)
        dist[goal] = 0.0
        heap = [(0.0, goal)]
        while heap:
            d, node = heapq.heappop(heap)
            if d > dist[node]:
                continue
            for arc in self.out_arc[self.out_off[node] : self.out_off[node + 1]]:
                nxt, through = int(self.arc_to[arc]), d + float(self.arc_len[arc])
                if through < dist[nxt]:
                    dist[nxt] = through
                    heapq.heappush(heap, (through, nxt))
        return dist


class _Builder:
    def __init__(self) -> None:
        self.nodes: list[tuple[float, float]] = []
        self.keys: dict[Any, int] = {}
        self.arcs: list[
            tuple[int, int, int, int, np.ndarray[Any, Any]]
        ] = []  # a, b, kind, cross, xy

    def node(self, key: Any, xy: Any) -> int:
        if key not in self.keys:
            self.keys[key] = len(self.nodes)
            self.nodes.append((float(xy[0]), float(xy[1])))
        return self.keys[key]

    def link(self, a: int, b: int, kind: int, cross: int, xy: np.ndarray[Any, Any]) -> None:
        if a != b and len(xy) >= 2:
            self.arcs.append((a, b, kind, cross, xy))


def _resample(xy: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    line = LineString(xy)
    n = max(int(np.ceil(line.length / STEP_M)), 1)
    return np.asarray([line.interpolate(d).coords[0] for d in np.linspace(0.0, line.length, n + 1)])


def build(graph: Graph, crossings: list[Zebra], verge_m: float = 1.2) -> WalkNet:
    """The walking network of ``graph`` with a crossing wherever a ``Zebra`` lies on a road."""
    b = _Builder()
    centre = [LineString(e.coords) for e in graph.edges]
    trim = _trims(graph, verge_m)
    # crossings by edge: the nearest road piece that runs the same way
    on_edge: dict[int, list[tuple[float, int]]] = {}
    for k, z in enumerate(crossings):
        p = Point(z.x, z.y)
        best, where = 0.6, -1
        for e, line in enumerate(centre):
            d = line.distance(p)
            if d < best:
                s = line.project(p)
                ahead = line.interpolate(min(s + 0.5, line.length))
                behind = line.interpolate(max(s - 0.5, 0.0))
                tan = np.array([ahead.x - behind.x, ahead.y - behind.y])
                if abs(float(tan @ [z.tx, z.ty])) > 0.9 * float(hypot(*tan)):
                    best, where = d, e
        if where >= 0:
            on_edge.setdefault(where, []).append((centre[where].project(p), k))
    end_node: dict[
        tuple[int, int, int], int
    ] = {}  # (edge, end 0=u 1=v, side 0=left 1=right of u->v)
    for e in range(len(graph.edges)):
        length = centre[e].length
        t_u, t_v = trim[(e, 0)], trim[(e, 1)]
        if length < t_u + t_v + 2.0 * MIN_ARC_M:
            continue
        for side, left in enumerate((True, False)):
            line = LineString(verge(graph, 2 * e, left, verge_m))

            def at(s: float, line: LineString = line, e: int = e) -> float:
                p = centre[e].interpolate(s)
                return float(line.project(p))

            stops = [(t_u, ("end", 0))]
            stops += [
                (s, ("cross", k))
                for s, k in sorted(on_edge.get(e, []))
                if t_u + MIN_ARC_M < s < length - t_v - MIN_ARC_M
            ]
            stops.append((length - t_v, ("end", 1)))
            nodes = []
            for s, (kind, ref) in stops:
                key = (e, ref, side) if kind == "end" else ("cross", ref, side)
                point = line.interpolate(at(s))
                nodes.append(b.node(key, point.coords[0]))
                if kind == "end":
                    end_node[(e, ref, side)] = nodes[-1]
            for (s0, _), (s1, _), a, c in zip(stops, stops[1:], nodes, nodes[1:], strict=False):
                piece = substring(line, at(s0), at(s1))
                xy = np.asarray(piece.coords)
                b.link(a, c, WALK, -1, xy)
                b.link(c, a, WALK, -1, xy[::-1])
    for k in sorted({k for items in on_edge.values() for _, k in items}):
        west, east = b.keys.get(("cross", k, 0)), b.keys.get(("cross", k, 1))
        if west is not None and east is not None:  # the two footpaths either side of the road
            chord = np.array([b.nodes[west], b.nodes[east]])
            b.link(west, east, CROSS, k, chord)
            b.link(east, west, CROSS, k, chord[::-1])
    _corners(graph, b, end_node)
    return _pack(b)


def _trims(graph: Graph, verge_m: float) -> dict[tuple[int, int], float]:
    """How far from a junction each road's footpath starts: clear of the roads that meet there."""
    out: dict[tuple[int, int], float] = {}
    for halves in graph.out:
        for h in halves:
            # the road's own continuation does not cross it, so only roads that turn away count
            others = [
                graph.edges[o >> 1].width_m
                for o in halves
                if o != h and np.cos(_heading(graph, o) - _heading(graph, h)) > -0.9
            ]
            out[(h >> 1, h & 1)] = (max(others) / 2.0 + verge_m + 0.5) if others else 0.0
    return out


def _heading(graph: Graph, half: int) -> float:
    xy = graph.edges[half >> 1].coords
    xy = xy if half % 2 == 0 else xy[::-1]
    return float(atan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0]))


def _corners(graph: Graph, b: _Builder, end_node: dict[tuple[int, int, int], int]) -> None:
    """Join each footpath end to the next road's round the corner of a junction."""
    for halves in graph.out:
        if len(halves) < 2:
            continue  # a dead end: a person turns round on the same footpath
        ring = sorted(halves, key=lambda h: _heading(graph, h))  # anticlockwise round the junction
        for h, nxt in zip(ring, ring[1:] + ring[:1], strict=True):
            # the next road lies to the left of h, so h's left side meets nxt's right side
            a = end_node.get((h >> 1, h & 1, _side_uv(h, True)))
            c = end_node.get((nxt >> 1, nxt & 1, _side_uv(nxt, False)))
            if a is not None and c is not None:
                chord = np.array([b.nodes[a], b.nodes[c]])
                b.link(a, c, CORNER, -1, chord)
                b.link(c, a, CORNER, -1, chord[::-1])


def _side_uv(half: int, left_of_travel: bool) -> int:
    """0 if that side of half-edge ``half`` is the left of its edge's u->v direction, else 1."""
    return (0 if left_of_travel else 1) if half % 2 == 0 else (1 if left_of_travel else 0)


def _pack(b: _Builder) -> WalkNet:
    seen: dict[tuple[int, int, int, int], int] = {}
    arcs: list[tuple[int, int, int, int, np.ndarray[Any, Any]]] = []
    for a, c, kind, cross, xy in b.arcs:
        key = (a, c, kind, cross)
        if key in seen:
            continue  # two corners of a two-road junction can coincide
        seen[key] = len(arcs)
        arcs.append((a, c, kind, cross, _resample(xy)))
    n = len(arcs)
    rev = np.full(n, -1, dtype="int64")
    for (a, c, kind, cross), i in seen.items():
        rev[i] = seen.get((c, a, kind, cross), -1)
    lens = np.array([float(LineString(p).length) for *_, p in arcs])
    sizes = np.array([len(p) for *_, p in arcs], dtype="int64")
    off = np.concatenate([[0], np.cumsum(sizes)]).astype("int64")
    m = len(b.nodes)
    src = np.array([a for a, *_ in arcs], dtype="int64")
    order = np.argsort(src, kind="stable")
    out_off = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=m))]).astype("int64")
    return WalkNet(
        node_xy=np.asarray(b.nodes, dtype="float64").reshape(-1, 2),
        arc_to=np.array([c for _, c, *_ in arcs], dtype="int64"),
        arc_rev=rev,
        arc_kind=np.array([k for _, _, k, *_ in arcs], dtype="int8"),
        arc_cross=np.array([x for *_, x, _ in arcs], dtype="int64"),
        arc_len=lens,
        arc_off=off,
        pts=np.vstack([p for *_, p in arcs]) if arcs else np.zeros((0, 2)),
        out_off=out_off,
        out_arc=order.astype("int64"),
    )


__all__ = ["CORNER", "CROSS", "STEP_M", "WALK", "WalkNet", "build"]
