"""Car parks with marked bays (FRK-189, second slice).

A car park is a ``field`` row of type ``car_park``: a rectangle beside an arterial. The bay
layout is not stored. ``layout`` derives it from the rectangle alone (double rows of bays either
side of an aisle), so the ground painter draws the lines and the Blender export parks cars on the
bays from the same function. Randomness comes from the sub-streams ``carparks:*`` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
from affine import Affine
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from fraktal.coast import UNBUILDABLE
from fraktal.ids import substream
from fraktal.world import make_layer

PROVENANCE = "procedural:fields"
CAR_PARK = "car_park"
BAY_WIDTH_M, BAY_LENGTH_M, AISLE_M = 2.6, 5.0, 6.5
MARGIN_M = 1.0  # unmarked asphalt round the rows
OCCUPANCY = (0.3, 0.85)  # share of bays holding a car, drawn per car park


@dataclass(frozen=True)
class CarParkConfig:
    count: int = 0  # car parks to try to place beside arterials; 0 means none
    side_m: tuple[float, float] = (40.0, 80.0)  # lot side lengths
    min_road_width_m: float = 10.0  # not on ramps
    max_road_width_m: float = 20.0  # nor on highways


@dataclass(frozen=True)
class Layout:
    lines: list[LineString]  # bay dividers
    bays: list[tuple[float, float, float]]  # centre x, centre y, heading in radians (anticlockwise)


def layout(lot: Polygon, angle_deg: float) -> Layout:
    """Bay dividers and centres of ``lot``, a rectangle turned ``angle_deg`` about its centre."""
    centre = lot.centroid
    flat = affinity.rotate(lot, -angle_deg, origin=centre)
    x0, y0, x1, y1 = flat.bounds
    columns = int((x1 - x0 - 2 * MARGIN_M) // BAY_WIDTH_M)
    module = 2 * BAY_LENGTH_M + AISLE_M
    modules = int((y1 - y0 - 2 * MARGIN_M) // module)
    lines: list[LineString] = []
    bays: list[tuple[float, float, float]] = []
    if columns < 1 or modules < 1:
        return Layout(lines, bays)
    left = x0 + (x1 - x0 - columns * BAY_WIDTH_M) / 2
    for m in range(modules):
        base = y0 + MARGIN_M + m * module
        for row_start in (base, base + BAY_LENGTH_M + AISLE_M):
            for i in range(columns + 1):
                x = left + i * BAY_WIDTH_M
                lines.append(LineString([(x, row_start), (x, row_start + BAY_LENGTH_M)]))
            for i in range(columns):
                bays.append(
                    (left + (i + 0.5) * BAY_WIDTH_M, row_start + BAY_LENGTH_M / 2, math.pi / 2)
                )
    theta = math.radians(angle_deg)
    turned = [affinity.rotate(line, angle_deg, origin=centre) for line in lines]
    cos, sin = math.cos(theta), math.sin(theta)
    moved = []
    for x, y, heading in bays:
        dx, dy = x - centre.x, y - centre.y
        moved.append(
            (centre.x + dx * cos - dy * sin, centre.y + dx * sin + dy * cos, heading + theta)
        )
    return Layout(turned, moved)


def parked_cars(
    lot: Polygon, angle_deg: float, seed: int, key: str, palette: int
) -> list[tuple[float, float, float, int]]:
    """Cars on a share of the bays: x, y, heading (anticlockwise from east), colour index."""
    bays = layout(lot, angle_deg).bays
    rng = substream(seed, f"carparks:fill:{key}")
    share = float(rng.uniform(*OCCUPANCY))
    out = []
    for x, y, heading in bays:
        full = rng.uniform() < share
        colour = int(rng.integers(0, palette))
        flip = math.pi if rng.uniform() < 0.5 else 0.0  # nose in or reversed in
        if full:
            out.append((x, y, heading + flip, colour))
    return out


def build_car_parks(
    roads: gpd.GeoDataFrame,
    landcover: Any,
    transform: Affine,
    crs: str,
    seed: int,
    config: CarParkConfig,
    obstacles: list[gpd.GeoDataFrame | None],
    world: str = "fields",
) -> gpd.GeoDataFrame | None:
    """``field`` rows of type ``car_park`` beside arterials, or None when none fit."""
    if config.count <= 0:
        return None
    candidates = roads[
        (roads.road_class == "arterial")
        & (roads.bridge == 0)
        & (roads.width_m >= config.min_road_width_m)
        & (roads.width_m <= config.max_road_width_m)
    ].sort_values("id")
    if candidates.empty:
        return None
    height, width = landcover.shape
    west, north = transform @ (0, 0)
    east, south = transform @ (width, height)
    inner = box(west, south, east, north).buffer(-4.0)
    carriageway = unary_union(
        [
            g.buffer(w / 2, cap_style="flat")
            for g, w in zip(roads.geometry, roads.width_m, strict=True)
        ]
    )
    taken = [g.buffer(2.0) for frame in obstacles if frame is not None for g in frame.geometry]
    inverse = ~transform
    rng = substream(seed, "carparks:place")
    features: list[dict[str, Any]] = []
    placed: list[Polygon] = []
    lines = list(candidates.geometry)
    widths = list(candidates.width_m)
    for _ in range(300 * config.count):
        if len(features) == config.count:
            break
        k = int(rng.integers(0, len(lines)))
        line, road_w = lines[k], widths[k]
        s = float(rng.uniform(0.1, 0.9)) * line.length
        side = 1.0 if rng.uniform() < 0.5 else -1.0
        w, d = (float(rng.uniform(*config.side_m)) for _ in range(2))
        a, b = line.interpolate(max(s - 1.0, 0.0)), line.interpolate(min(s + 1.0, line.length))
        heading = math.atan2(b.y - a.y, b.x - a.x)
        mid = line.interpolate(s)
        nx, ny = -math.sin(heading) * side, math.cos(heading) * side
        reach = road_w / 2 + d / 2  # one lot edge flush with the carriageway
        cx, cy = mid.x + nx * reach, mid.y + ny * reach
        angle = math.degrees(heading) % 180.0
        lot = affinity.rotate(
            box(cx - w / 2, cy - d / 2, cx + w / 2, cy + d / 2), angle, origin=(cx, cy)
        )
        if not inner.contains(lot) or lot.intersection(carriageway).area > 1.0:
            continue
        if any(lot.intersects(g) for g in [*taken, *placed]):
            continue
        if not _dry(lot, landcover, inverse):
            continue
        placed.append(lot.buffer(3.0))
        features.append(
            {
                "geometry": lot,
                "provenance": PROVENANCE,
                "field_type": CAR_PARK,
                "row_angle_deg": angle,
            }
        )
    if not features:
        return None
    return make_layer("field", world, features, crs)


def _dry(lot: Polygon, landcover: Any, inverse: Affine) -> bool:
    x0, y0, x1, y1 = lot.bounds
    for x in np.arange(x0, x1, 5.0):
        for y in np.arange(y0, y1, 5.0):
            col, row = inverse @ (float(x), float(y))
            r, c = int(math.floor(row)), int(math.floor(col))
            inside = 0 <= r < landcover.shape[0] and 0 <= c < landcover.shape[1]
            if inside and landcover[r, c] in UNBUILDABLE:
                return False
    return True


__all__ = ["CAR_PARK", "CarParkConfig", "Layout", "build_car_parks", "layout", "parked_cars"]
