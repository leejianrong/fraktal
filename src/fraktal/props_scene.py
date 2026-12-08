"""Props placed in a 3D scene and packed for Blender (FRK-124).

``sample`` picks where props go (open ground, clear of buildings and roads; tuk-tuks on streets) and
``pack`` turns them into flat arrays, the way buildings are, so Blender only reads data. A prop's
class comes from the catalogue below, never from the model that made the shape. Randomness only
through ``substream`` (ADR-0003).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely.geometry import Point

from fraktal.ids import substream
from fraktal.labels3d import CLASSES
from fraktal.propgen import GENERATORS, MATERIALS
from fraktal.render import ROAD_ARTERIAL, ROAD_LOCAL
from fraktal.trees3d import wall_distance

Array = np.ndarray[Any, Any]

PROP_CLASS = {
    "container": "yard_object",
    "water_tank": "yard_object",
    "market_stall": "yard_object",
    "kerb_stall": "yard_object",
    "kerb_sign": "yard_object",
    "signboard": "yard_object",
    "tuk_tuk": "vehicle",
    "silo": "yard_object",
    "motorbike": "vehicle",
    "minibus": "vehicle",
    "jeepney": "vehicle",
    "car": "vehicle",
    "dumpster": "yard_object",
    "barrel_stack": "yard_object",
    "rubbish_pile": "yard_object",
    "pedestrian": "person",
}
MIX = {
    "container": 0.12,
    "water_tank": 0.22,
    "market_stall": 0.28,
    "signboard": 0.18,
    "tuk_tuk": 0.20,
}
STREET_MIX = {  # the street pass (FRK-112): vehicles and people on the road, bins and litter by it
    "motorbike": 0.30,
    "minibus": 0.08,
    "pedestrian": 0.22,
    "dumpster": 0.08,
    "barrel_stack": 0.12,
    "rubbish_pile": 0.20,
}
STREET_DENSITY_RATIO = 1.5  # street props per km2, as a multiple of the scene prop density
# A city's street (FRK-147): the share of each kind, and how many times the base street density.
# Set by eye from the ground photos (Manila: jeepneys, tricycles, motorbikes and parked cars with
# a stall at most kerbs; Nairobi: matatus, boda-boda motorbikes and cars; Khartoum: pickups and
# vans, rickshaws, a few stalls). A biome without an entry keeps ``STREET_MIX`` at one times.
CITY_STREET: dict[str, tuple[float, dict[str, float]]] = {
    "manila_quezon": (7.0, {"motorbike": 0.22, "car": 0.18, "jeepney": 0.10, "tuk_tuk": 0.08,
                            "pedestrian": 0.14, "kerb_stall": 0.12, "kerb_sign": 0.06,
                            "dumpster": 0.04, "rubbish_pile": 0.06}),
    "nairobi_centre": (7.0, {"car": 0.30, "minibus": 0.14, "motorbike": 0.16, "pedestrian": 0.22,
                             "kerb_stall": 0.08, "dumpster": 0.04, "rubbish_pile": 0.06}),
    "khartoum_city": (5.0, {"car": 0.26, "minibus": 0.14, "tuk_tuk": 0.10, "motorbike": 0.12,
                            "pedestrian": 0.14, "kerb_stall": 0.10, "rubbish_pile": 0.14}),
    # FRK-151, set by eye from each city's ground photos
    "accra": (6.0, {"car": 0.28, "minibus": 0.16, "motorbike": 0.06, "pedestrian": 0.22,
                    "kerb_stall": 0.16, "dumpster": 0.04, "rubbish_pile": 0.08}),
    "kampala": (7.0, {"motorbike": 0.28, "minibus": 0.18, "car": 0.18, "pedestrian": 0.20,
                      "kerb_stall": 0.08, "rubbish_pile": 0.08}),
    "dar_es_salaam": (7.0, {"car": 0.26, "minibus": 0.18, "motorbike": 0.14, "tuk_tuk": 0.10,
                            "pedestrian": 0.20, "kerb_stall": 0.08, "rubbish_pile": 0.04}),
    "jakarta": (8.0, {"motorbike": 0.34, "car": 0.20, "minibus": 0.08, "tuk_tuk": 0.06,
                      "pedestrian": 0.14, "kerb_stall": 0.10, "rubbish_pile": 0.04,
                      "kerb_sign": 0.04}),
    "cebu": (8.0, {"motorbike": 0.26, "jeepney": 0.14, "tuk_tuk": 0.12, "car": 0.14,
                   "pedestrian": 0.16, "kerb_stall": 0.12, "kerb_sign": 0.06}),
    "mandalay": (6.0, {"motorbike": 0.38, "car": 0.16, "tuk_tuk": 0.10, "pedestrian": 0.14,
                       "kerb_stall": 0.10, "rubbish_pile": 0.08, "dumpster": 0.04}),
}  # fmt: skip


def street_plan(biome: str) -> tuple[float, dict[str, float]]:
    """(multiple of the base street density, mix of kinds) for ``biome``'s street pass."""
    return CITY_STREET.get(biome, (1.0, STREET_MIX))


# a "kerb_stall" is a market stall of the street pass: sampled on the road, then moved off it
ON_STREET = (
    "tuk_tuk",
    "motorbike",
    "minibus",
    "jeepney",
    "car",
    "pedestrian",
    "kerb_stall",
    "kerb_sign",
)
HALF_EXTENT = {  # half length, half width in metres, for the clearance check
    "container": (3.1, 1.3), "water_tank": (0.8, 0.8), "market_stall": (1.5, 1.1),
    "signboard": (1.3, 0.4), "kerb_sign": (1.3, 0.4), "kerb_stall": (1.5, 1.1),
    "tuk_tuk": (1.5, 0.8), "silo": (2.6, 2.6),
    "motorbike": (1.05, 0.45), "minibus": (2.75, 1.0), "dumpster": (1.25, 0.8),
    "jeepney": (3.6, 1.05), "car": (2.5, 0.95),
    "barrel_stack": (0.95, 0.65), "rubbish_pile": (1.7, 1.7), "pedestrian": (0.3, 0.35),
}  # fmt: skip
VARIANTS = 8  # distinct shapes per kind, so a tile reuses geometry the way instancing would
OPEN_GROUND = (20, 30, 40, 60)  # shrub, grass, crop, bare
STREET = (ROAD_LOCAL, ROAD_ARTERIAL)  # the road raster's local and arterial codes
SCALE_SIGMA, SCALE_LIMITS = 0.04, (0.92, 1.08)  # a log-normal size jitter, clamped
TINT = (0.85, 0.95, 1.05, 1.15)  # brightness of every part colour, one step per prop
WEAR = ((1.0, 0.0), (0.93, 0.12), (0.84, 0.25))  # (colour multiplier, roughness added)
WEAR_P = (0.5, 0.3, 0.2)
MIN_SEPARATION_M = 4.0
CANDIDATES_PER_PROP = 12
QUOTA_BOOST = 4  # more candidates per prop when every kind has a quota


def _lookup(raster: Array, gsd_m: float, side: int, x: Array, y: Array) -> Array:
    row = np.clip(side - 1 - (y / gsd_m).astype(int), 0, side - 1)
    col = np.clip((x / gsd_m).astype(int), 0, side - 1)
    return np.asarray(raster[row, col])


def sample(
    surface: Array,
    mask: Array,
    road: Array | None,
    gsd_m: float,
    side: int,
    density_per_km2: float,
    seed: int,
    street_codes: tuple[int, ...] = STREET,
    walls: list[list[float]] | None = None,
    mix: dict[str, float] | None = None,
    stream: str = "props:sample",
    avoid: list[dict[str, Any]] | None = None,
    quota: bool = False,
) -> list[dict[str, Any]]:
    """Props as dicts (kind, variant, x, y, yaw, class). ``mask`` > 0 is a building footprint;
    ``walls`` (segments x0 y0 x1 y1 in tile metres) keep props from standing in a compound wall.
    ``mix`` and ``stream`` pick another kind of prop with its own random draws (the street pass);
    ``avoid`` are props already placed, which new ones keep their distance from. With ``quota`` each
    kind gets its share of the count (more candidates are tried): vehicles must land on the narrow
    road raster and are rejected far more often than bins, which would otherwise take over a mix."""
    mix = MIX if mix is None else mix
    size_m = side * gsd_m
    n = int(round(density_per_km2 * size_m * size_m / 1e6))
    if n <= 0:
        return []
    rng = substream(seed, stream)
    count = n * CANDIDATES_PER_PROP * (QUOTA_BOOST if quota else 1)
    kinds = list(mix)
    kind_idx = rng.choice(
        len(kinds), size=count, p=np.asarray(list(mix.values())) / sum(mix.values())
    )
    xs, ys = rng.uniform(0, size_m, count), rng.uniform(0, size_m, count)
    yaw = rng.uniform(0, 2 * math.pi, count)
    variant = rng.integers(0, VARIANTS, count)
    ok = np.ones(count, dtype=bool)
    for k, kind in enumerate(kinds):
        sel = kind_idx == k
        hl, hw = HALF_EXTENT[kind]
        clear = np.ones(count, dtype=bool)
        for da, db in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            px = xs + da * hl * np.cos(yaw) - db * hw * np.sin(yaw)
            py = ys + da * hl * np.sin(yaw) + db * hw * np.cos(yaw)
            inside = (px >= 0) & (px < size_m) & (py >= 0) & (py < size_m)
            free = _lookup(mask, gsd_m, side, px, py) == 0
            if kind in ON_STREET:
                where = (
                    np.ones(count, dtype=bool)
                    if road is None
                    else np.isin(_lookup(road, gsd_m, side, px, py), street_codes)
                )
            else:
                where = np.isin(_lookup(surface, gsd_m, side, px, py), OPEN_GROUND)
                if road is not None:
                    where &= _lookup(road, gsd_m, side, px, py) == 0
            clear &= inside & free & where
        ok &= ~sel | clear
        if kind in ON_STREET and road is None:
            ok &= ~sel
    if walls:
        reach = np.array([max(HALF_EXTENT[k]) for k in kinds])[kind_idx] + 0.3
        ok &= wall_distance(xs, ys, np.asarray(walls, dtype="float64").reshape(-1, 4)) > reach
    vary = substream(seed, "props:vary" if stream == "props:sample" else f"{stream}:vary")
    scales = np.clip(np.exp(vary.normal(0.0, SCALE_SIGMA, count)), *SCALE_LIMITS)
    tints = vary.integers(0, len(TINT), count)
    wears = vary.choice(len(WEAR), size=count, p=WEAR_P)
    chosen: list[dict[str, Any]] = []
    placed = np.array([[p["x"], p["y"]] for p in avoid or []]).reshape(-1, 2)
    room = {k: math.ceil(n * w / sum(mix.values())) for k, w in mix.items()}
    for i in np.flatnonzero(ok):
        if len(chosen) >= n:
            break
        if quota and room[kinds[int(kind_idx[i])]] <= 0:
            continue
        p = np.array([xs[i], ys[i]])
        if len(placed) and np.min(np.hypot(*(placed - p).T)) < MIN_SEPARATION_M:
            continue
        kind = kinds[int(kind_idx[i])]
        room[kind] -= 1
        placed = np.vstack([placed, p])
        chosen.append(
            {
                "kind": kind,
                "variant": int(variant[i]),
                "x": round(float(xs[i]), 2),
                "y": round(float(ys[i]), 2),
                "yaw": round(float(yaw[i]), 4),
                "scale": round(float(scales[i]), 3),
                "tint": int(tints[i]),
                "wear": int(wears[i]),
                "class": CLASSES[PROP_CLASS[kind]],
            }
        )
    return chosen


KERB_LANE_M = {  # from the carriageway edge
    "tuk_tuk": 1.2, "motorbike": 0.9, "minibus": 1.5, "jeepney": 1.7, "car": 1.3,
}  # fmt: skip
SIGN_SETBACK_M = 0.9  # a roadside sign stands this far outside the carriageway edge
STALL_SETBACK_M = 1.6  # a stall stands this far outside the carriageway edge, its front to the road
FOOTPATH_M = 0.9  # a pedestrian stands this far outside the carriageway edge
ALIGN_JITTER = 0.1  # radians of yaw wobble so a row of parked bikes is not ruled


def align_to_roads(
    props: list[dict[str, Any]],
    roads: list[tuple[Any, float]],
    mask: Array,
    gsd_m: float,
    side: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Vehicles face along the nearest road and pull in to the kerb; people stand on the footpath.

    ``roads`` are (centreline in tile metres, carriageway width in metres). A person keeps the
    place they were given when the footpath spot is a building or off the tile. Props that are not
    on the street, and every other field of a prop, are left as they were.
    """
    if not roads or not props:
        return props
    from shapely.strtree import STRtree

    tree = STRtree([line for line, _ in roads])
    rng = substream(seed, "props:align")
    size_m = side * gsd_m
    out: list[dict[str, Any]] = []
    for prop in props:
        kind = prop["kind"]
        draw = rng.uniform(-1.0, 1.0, 2)  # drawn for every prop, so one change moves nothing else
        flip = rng.uniform() < 0.5
        if kind not in ON_STREET:
            out.append(prop)
            continue
        point = Point(prop["x"], prop["y"])
        line, width = roads[int(tree.nearest(point))]
        at = float(line.project(point))
        a, b = line.interpolate(max(at - 1.0, 0.0)), line.interpolate(min(at + 1.0, line.length))
        tx, ty = b.x - a.x, b.y - a.y
        norm = math.hypot(tx, ty)
        if norm == 0:
            out.append(prop)
            continue
        tx, ty = tx / norm, ty / norm
        centre = line.interpolate(at)
        sign = 1.0 if tx * (prop["y"] - centre.y) - ty * (prop["x"] - centre.x) >= 0 else -1.0
        heading = math.atan2(ty, tx)
        new = dict(prop)
        if kind == "kerb_stall":
            reach = width / 2 + STALL_SETBACK_M
            x, y = centre.x - ty * sign * reach, centre.y + tx * sign * reach
            row = int(np.clip(side - 1 - y / gsd_m, 0, side - 1))
            col = int(np.clip(x / gsd_m, 0, side - 1))
            if not (0 <= x < size_m and 0 <= y < size_m and mask[row, col] == 0):
                continue  # no room beside the road: no stall
            new["x"], new["y"] = round(x, 2), round(y, 2)
            new["yaw"] = round(heading + (math.pi if sign < 0 else 0.0) + draw[0] * 0.05, 4)
        elif kind == "kerb_sign":
            reach = width / 2 + SIGN_SETBACK_M
            x, y = centre.x - ty * sign * reach, centre.y + tx * sign * reach
            row = int(np.clip(side - 1 - y / gsd_m, 0, side - 1))
            col = int(np.clip(x / gsd_m, 0, side - 1))
            if not (0 <= x < size_m and 0 <= y < size_m and mask[row, col] == 0):
                continue
            new["x"], new["y"] = round(x, 2), round(y, 2)
            new["yaw"] = round(
                heading + math.pi / 2 + (math.pi if flip else 0.0) + draw[0] * 0.15, 4
            )
        elif kind == "pedestrian":
            reach = width / 2 + FOOTPATH_M
            x, y = centre.x - ty * sign * reach, centre.y + tx * sign * reach
            row = int(np.clip(side - 1 - y / gsd_m, 0, side - 1))
            col = int(np.clip(x / gsd_m, 0, side - 1))
            if 0 <= x < size_m and 0 <= y < size_m and mask[row, col] == 0:
                new["x"], new["y"] = round(x, 2), round(y, 2)
            new["yaw"] = round(heading + (math.pi if flip else 0.0) + draw[0] * 0.5, 4)
        else:
            reach = max(width / 2 - KERB_LANE_M[kind], 0.3)
            x, y = centre.x - ty * sign * reach, centre.y + tx * sign * reach
            if 0 <= x < size_m and 0 <= y < size_m:
                new["x"], new["y"] = round(x, 2), round(y, 2)
            new["yaw"] = round(heading + (math.pi if flip else 0.0) + draw[0] * ALIGN_JITTER, 4)
        out.append(new)
    return out


def yard_props(sites: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Containers, tanks and silos in the yards of industrial sites.

    Each site is ``{"id", "yard": Polygon, "yaw"}``: the free apron in tile metres, clear of the
    halls, and the angle of the road it fronts. Containers stand along that angle. Props come
    from a stream per site, so one site never moves another's.
    """
    out: list[dict[str, Any]] = []
    vary = substream(seed, "props:yard:vary")
    for site in sorted(sites, key=lambda s: str(s["id"])):
        rng = substream(seed, f"props:yard:{site['id']}")
        yard = site["yard"]
        if yard.is_empty:
            continue
        x0, y0, x1, y1 = yard.bounds
        want = int(yard.area / 55.0)  # one object per ~55 m2 of apron
        placed: list[tuple[float, float, float]] = []
        for _ in range(want * 10):
            if len(placed) >= want:
                break
            kind = ("container", "container", "container", "water_tank", "silo")[
                int(rng.integers(0, 5))
            ]
            r = max(HALF_EXTENT[kind])
            x, y = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
            if not yard.buffer(-r).contains(Point(x, y)):
                continue
            if any(math.hypot(x - px, y - py) < r + pr + 1.2 for px, py, pr in placed):
                continue
            placed.append((x, y, r))
            turn = math.pi / 2 if rng.uniform() < 0.3 else 0.0
            spin = float(rng.uniform(0, 6.28))
            yaw = float(site.get("yaw", 0.0)) + turn if kind == "container" else spin
            scale = float(np.clip(np.exp(vary.normal(0, SCALE_SIGMA)), *SCALE_LIMITS))
            out.append(
                {
                    "kind": kind,
                    "variant": int(rng.integers(0, VARIANTS)),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "yaw": round(yaw, 4),
                    "scale": round(scale, 3),
                    "tint": int(vary.integers(0, len(TINT))),
                    "wear": int(vary.choice(len(WEAR), p=WEAR_P)),
                    "class": CLASSES[PROP_CLASS[kind]],
                }
            )
    return out


def repeat_stats(props: list[dict[str, Any]]) -> dict[str, Any]:
    """How much a tile repeats itself. A rate is the share of props whose shape (kind and variant)
    or look (shape, tint and wear) was already used by an earlier prop in the tile."""
    looks = {(p["kind"], p["variant"], p.get("tint", 0), p.get("wear", 0)) for p in props}
    shapes = {(p["kind"], p["variant"]) for p in props}
    n = len(props)
    return {
        "count": n,
        "distinct_shapes": len(shapes),
        "distinct_looks": len(looks),
        "shape_repeat_rate": round(1.0 - len(shapes) / n, 3) if n else 0.0,
        "look_repeat_rate": round(1.0 - len(looks) / n, 3) if n else 0.0,
    }


def _look(name: str, tint: int, wear: int) -> tuple[str, list[float], float, float]:
    rgb, rough, metallic = MATERIALS[name]
    mult, extra = TINT[tint] * WEAR[wear][0], WEAR[wear][1]
    colour = [round(min(1.0, c * mult), 4) for c in rgb]
    return f"{name}~t{tint}w{wear}", colour, round(min(1.0, rough + extra), 3), metallic


def pack(props: list[dict[str, Any]]) -> dict[str, Any]:
    """Flat arrays for Blender: ``vertices`` (N, 3), triangle ``faces`` (M, 3), ``face_material``
    (an index into ``materials``), ``face_owner`` (the prop each face belongs to) and ``materials``
    (``[name, rgb, roughness, metallic]``)."""
    cache: dict[tuple[str, int], Any] = {}
    slots: dict[str, int] = {}  # looks in order of first use
    looks: list[list[Any]] = []
    verts_out: list[Array] = []
    faces_out: list[Array] = []
    mat_out: list[Array] = []
    owner_out: list[Array] = []
    offset = 0
    for index, prop in enumerate(props):
        key = (prop["kind"], prop["variant"])
        if key not in cache:
            cache[key] = GENERATORS[prop["kind"]](prop["variant"])
        c, s = math.cos(prop["yaw"]), math.sin(prop["yaw"])
        k = prop.get("scale", 1.0)
        for part in cache[key].parts:
            v = part.verts * k
            moved = np.column_stack(
                [
                    prop["x"] + c * v[:, 0] - s * v[:, 1],
                    prop["y"] + s * v[:, 0] + c * v[:, 1],
                    v[:, 2],
                ]
            )
            look = _look(part.material, prop.get("tint", 2), prop.get("wear", 0))
            if look[0] not in slots:
                slots[look[0]] = len(looks)
                looks.append(list(look))
            verts_out.append(moved.astype("float32"))
            faces_out.append(part.faces.astype("int32") + offset)
            mat_out.append(np.full(len(part.faces), slots[look[0]], dtype="int16"))
            owner_out.append(np.full(len(part.faces), index, dtype="int32"))
            offset += len(v)
    if not verts_out:
        empty = np.zeros((0, 3))
        return {
            "vertices": empty.astype("float32"), "faces": empty.astype("int32"),
            "face_material": np.zeros(0, "int16"), "face_owner": np.zeros(0, "int32"),
            "materials": [],
        }  # fmt: skip
    return {
        "vertices": np.vstack(verts_out),
        "faces": np.vstack(faces_out),
        "face_material": np.concatenate(mat_out),
        "face_owner": np.concatenate(owner_out),
        "materials": looks,
    }
