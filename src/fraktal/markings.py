"""Road surface detail seen from the street: lane lines, crossings, kerbs, pavements (FRK-153).

The painted road is one flat colour. From eye level that is half of every frame, and the evaluation
segmenter reads it as pavement (Manila-Quezon 0.20 of the frame against 0.02 in the photos). This
module makes thin boxes along the road centre lines, in tile metres: white lane lines and zebra
stripes a centimetre or two above the road, kerbs and pavements 12 cm up. They are cut wherever a
junction, a building or a wall is in the way, and packed like the compound walls
(``compounds.pack``) for one mesh in Blender. A biome takes part by having an entry in ``STYLES``;
the others are unchanged.

Pure geometry from the road lines: no randomness, so the same world gives the same marks.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from fraktal.ids import substream

Array = np.ndarray[Any, Any]

MATERIALS: dict[str, tuple[tuple[float, float, float], float, float]] = {
    "line-white": ((0.80, 0.80, 0.77), 0.7, 0.0),
    "line-yellow": ((0.78, 0.62, 0.10), 0.7, 0.0),
    "kerb": ((0.58, 0.56, 0.53), 0.9, 0.0),
    "pavement": ((0.50, 0.46, 0.42), 0.95, 0.0),
    # Road wear (FRK-167), set against the asphalt grey of ground_soil.SEALED_LOCAL_RGB (0.33).
    "road-patch": ((0.21, 0.21, 0.22), 0.9, 0.0),  # a fresh dark patch over a trench
    "road-patch-pale": ((0.41, 0.40, 0.38), 0.95, 0.0),  # an old sun-bleached one
    "road-stain": ((0.24, 0.24, 0.24), 0.8, 0.0),  # oil, and the grime along a gutter
    "road-polish": ((0.35, 0.35, 0.35), 0.8, 0.0),  # tyre tracks worn smooth
    "road-crack": ((0.11, 0.11, 0.11), 0.95, 0.0),
    "manhole": ((0.19, 0.19, 0.19), 0.5, 0.0),
    # Kerb and pavement wear (FRK-175), set against the kerb (0.58) and pavement (0.50, 0.46, 0.42).
    "kerb-grime": ((0.22, 0.20, 0.18), 0.95, 0.0),  # road dirt up the face of a kerb
    "kerb-scuff": ((0.74, 0.72, 0.66), 0.9, 0.0),  # paint and concrete scraped bright on top
    "pavement-stain": ((0.34, 0.31, 0.28), 0.95, 0.0),
    "pavement-crack": ((0.12, 0.11, 0.10), 0.95, 0.0),
    "pavement-hole": ((0.20, 0.18, 0.16), 0.95, 0.0),  # a missing paver
    "weed": ((0.22, 0.38, 0.12), 0.9, 0.0),
}
LINE_M = 0.15  # width of a painted line
PAINT_M = 0.015  # paint stands this high above the road
KERB_M, KERB_HEIGHT_M = 0.20, 0.12
DASH_M, PERIOD_M = 3.0, 8.0
ZEBRA_STRIPE_M, ZEBRA_PITCH_M, ZEBRA_DEPTH_M = 0.5, 1.0, 3.0
STEP_M = 1.5  # length of one kerb or pavement piece
MIN_PAVED_M = 6.0  # narrower roads, footpaths and tracks get no kerb or marks
LANE_LINES_FROM_M = 18.0  # an arterial this wide gets lane lines either side of its centre


@dataclass(frozen=True)
class Style:
    centre: str  # "dashed" or "none"
    zebra: bool
    kerb: bool
    pavement_m: float  # width of a raised pavement beyond the kerb, 0 for none


STYLES: dict[str, Style] = {
    "manila_quezon": Style(
        "dashed", True, True, 1.8
    ),  # marked asphalt; a narrow pavement, so people have somewhere to walk
    "nairobi_centre": Style("dashed", True, True, 2.5),  # paver pavements, bollards, markings
    "accra": Style("dashed", True, True, 1.2),
    "cebu": Style("dashed", True, True, 1.5),
    "dar_es_salaam": Style("dashed", True, True, 2.0),
    "jakarta": Style("dashed", True, True, 1.5),
    "kampala": Style("dashed", True, True, 1.5),
    "mandalay": Style("dashed", True, True, 1.5),
    # Rural biomes with highways (FRK-189): painted lanes on the sealed roads, no kerbs or crossings
    "river_plain": Style("dashed", False, False, 0.0),
    "arid_badlands": Style("dashed", False, False, 0.0),
    "khartoum_city": Style(
        "none", False, True, 1.5
    ),  # faint markings; a worn pavement strip for people to walk on
}

Part = tuple[list[tuple[float, float]], float, float, str]  # quad, base z, top z, material

WEAR_TOP_M = 0.004  # wear lies under the paint (PAINT_M) and is staggered so overlaps do not fight
TRACK_OFFSET_M, TRACK_WIDTH_M, TRACK_STEP_M = 0.85, 0.65, 3.0
PATCH_EVERY_M, MANHOLE_EVERY_M, CRACK_EVERY_M = 25.0, 70.0, 30.0
GUTTER_M = 0.4  # grime on the road beside a kerb
KERB_GRIME_M = 0.03  # thickness of the dirt on a kerb's road-side face
PAVEMENT_STAIN_EVERY_M, PAVEMENT_CRACK_EVERY_M, PAVEMENT_HOLE_EVERY_M = 6.0, 9.0, 14.0
WEED_EVERY_M = 3.0


@dataclass(frozen=True)
class RoadLine:
    xy: Sequence[tuple[float, float]]  # tile metres
    width_m: float
    road_class: str


def _paved(r: RoadLine) -> bool:
    return r.road_class in ("arterial", "local") and r.width_m >= MIN_PAVED_M


def _frame(line: LineString, s: float) -> tuple[float, float, float, float]:
    """Point and unit tangent of ``line`` at arc length ``s``."""
    a, b = line.interpolate(max(s - 0.5, 0.0)), line.interpolate(min(s + 0.5, line.length))
    dx, dy = b.x - a.x, b.y - a.y
    n = math.hypot(dx, dy) or 1.0
    p = line.interpolate(s)
    return p.x, p.y, dx / n, dy / n


def _quad(
    line: LineString, s0: float, s1: float, off0: float, off1: float
) -> list[tuple[float, float]]:
    """The strip of ``line`` between arc lengths ``s0`` and ``s1`` and left offsets off0 to off1."""
    out = []
    for s, off in ((s0, off0), (s1, off0), (s1, off1), (s0, off1)):
        x, y, tx, ty = _frame(line, s)
        out.append((x - ty * off, y + tx * off))  # the left of the direction of travel
    return out


def _cut(quad: list[tuple[float, float]], zone: Any) -> bool:
    cx = sum(p[0] for p in quad) / 4.0
    cy = sum(p[1] for p in quad) / 4.0
    return bool(zone is not None and not zone.is_empty and zone.contains(Point(cx, cy)))


def _pavement_width(
    r: RoadLine, style: Style, seed: int | None, share: float, width_m: float | None
) -> float:
    """The pavement width beside ``r``: the style's (or ``width_m``) on a ``share`` of roads."""
    width = style.pavement_m if width_m is None else width_m
    if width <= 0 or share >= 1.0:
        return max(width, 0.0)
    if share <= 0:
        return 0.0
    x, y = r.xy[0]
    rng = substream(0 if seed is None else seed, f"markings:pavement:{x:.1f}:{y:.1f}")
    return width if float(rng.uniform()) < share else 0.0


def build(
    roads: Sequence[RoadLine],
    hazards: Any,
    biome: str,
    seed: int | None = None,
    pavement_share: float = 1.0,
    pavement_m: float | None = None,
) -> list[Part]:
    """Marks and raised edges for ``roads`` in a biome with a ``STYLES`` entry, else none.

    ``pavement_share`` is the share of roads that get a raised pavement (decided per road from
    the seed) and ``pavement_m`` overrides its width; by default every road has the style's.

    ``hazards`` is a shapely geometry (building footprints, walls) that raised edges keep out of.
    With a ``seed`` the road also gets wear (patches, cracks, stains, manholes, tyre tracks),
    drawn from the world seed so the same world wears the same way.
    """
    style = STYLES.get(biome)
    if style is None:
        return []
    paved = [r for r in roads if _paved(r)]
    lines = [LineString(r.xy) for r in paved]
    carriage = [
        ln.buffer(r.width_m / 2.0, cap_style="flat") for ln, r in zip(lines, paved, strict=True)
    ]
    junctions = []  # where two carriageways overlap, and a little beyond
    for i in range(len(paved)):
        for j in range(i + 1, len(paved)):
            overlap = carriage[i].intersection(carriage[j])
            if not overlap.is_empty:
                junctions.append(overlap.buffer(2.0))
    junction_zone = unary_union(junctions) if junctions else None
    if junction_zone is not None:
        shapely.prepare(junction_zone)
    parts: list[Part] = []
    for i, (ln, r) in enumerate(zip(lines, paved, strict=True)):
        others = (
            unary_union([c for k, c in enumerate(carriage) if k != i])
            if len(carriage) > 1
            else None
        )
        keep_out = unary_union([g for g in (others, hazards) if g is not None and not g.is_empty])
        shapely.prepare(keep_out)
        half = r.width_m / 2.0
        kerbside = replace(
            style, pavement_m=_pavement_width(r, style, seed, pavement_share, pavement_m)
        )
        if style.centre == "dashed":
            offsets, material = [0.0], "line-white"
            if r.road_class == "arterial" and r.width_m >= LANE_LINES_FROM_M:
                offsets = [-r.width_m / 4.0, r.width_m / 4.0]
            for off in offsets:
                s = 0.0
                while s + DASH_M <= ln.length:
                    q = _quad(ln, s, s + DASH_M, off - LINE_M / 2, off + LINE_M / 2)
                    if not _cut(q, junction_zone):
                        parts.append((q, 0.0, PAINT_M, material))
                    s += PERIOD_M
            if r.road_class == "arterial" and r.width_m >= LANE_LINES_FROM_M:  # a solid centre
                s = 0.0
                while s + STEP_M <= ln.length:
                    q = _quad(ln, s, s + STEP_M, -LINE_M, LINE_M)
                    if not _cut(q, junction_zone):
                        parts.append((q, 0.0, PAINT_M, "line-yellow"))
                    s += STEP_M
        for side in (-1.0, 1.0):
            reach = [(half, half + KERB_M, "kerb")] if style.kerb else []
            if kerbside.pavement_m > 0:
                reach.append((half + KERB_M, half + KERB_M + kerbside.pavement_m, "pavement"))
            for a, b, material in reach:
                s = 0.0
                while s + STEP_M <= ln.length:
                    q = _quad(ln, s, s + STEP_M, side * a, side * b)
                    if not _cut(q, keep_out):
                        parts.append((q, 0.0, KERB_HEIGHT_M, material))
                    s += STEP_M
        if seed is not None:
            parts += _wear(ln, r, kerbside, keep_out, junction_zone, seed, i)
    if style.zebra:
        parts += _zebras(paved, lines)
    return parts


def _rect(
    x: float, y: float, half_along: float, half_across: float, angle: float
) -> list[tuple[float, float]]:
    """A rectangle centred on (x, y), its long side along ``angle`` radians."""
    c, s = math.cos(angle), math.sin(angle)
    return [
        (x + c * a - s * b, y + s * a + c * b)
        for a, b in (
            (-half_along, -half_across),
            (half_along, -half_across),
            (half_along, half_across),
            (-half_along, half_across),
        )
    ]


def _wear(
    ln: LineString,
    road: RoadLine,
    style: Style,
    keep_out: Any,
    junction_zone: Any,
    seed: int,
    index: int,
) -> list[Part]:
    """Wear on one carriageway: tyre tracks and oil, patches, manholes, cracks and gutter grime."""
    rng = substream(seed, f"road-wear:{index}")
    half, length = road.width_m / 2.0, ln.length
    parts: list[Part] = []
    count = 0

    def add(
        quad: list[tuple[float, float]], material: str, zone: Any = keep_out, base: float = 0.0,
        height: float | None = None,
    ) -> None:  # fmt: skip
        nonlocal count
        if _cut(quad, zone) or _cut(quad, junction_zone):
            return
        top = base + (WEAR_TOP_M if height is None else height) + 0.0005 * (count % 6)
        parts.append((quad, base, top, material))
        count += 1

    for lane in (-half / 2.0, half / 2.0):  # two lanes, tracks under the wheels, oil between
        s = 0.0
        while s + TRACK_STEP_M <= length:
            for side in (-1.0, 1.0):
                if rng.uniform() < 0.9:
                    c = lane + side * TRACK_OFFSET_M
                    track = _quad(
                        ln, s, s + TRACK_STEP_M, c - TRACK_WIDTH_M / 2, c + TRACK_WIDTH_M / 2
                    )
                    add(track, "road-polish")
            if rng.uniform() < 0.4:
                add(_quad(ln, s, s + TRACK_STEP_M, lane - 0.15, lane + 0.15), "road-stain")
            s += TRACK_STEP_M
    if style.kerb:
        for side in (-1.0, 1.0):
            s = 0.0
            while s + STEP_M <= length:
                if rng.uniform() < 0.8:
                    add(
                        _quad(ln, s, s + STEP_M, side * (half - GUTTER_M), side * half),
                        "road-stain",
                    )
                s += STEP_M
    for _ in range(int(rng.poisson(length / PATCH_EVERY_M))):
        x, y, tx, ty = _frame(ln, float(rng.uniform(0, length)))
        off = float(rng.uniform(-half + 1.4, half - 1.4))  # the whole patch stays on the road
        cx, cy = x - ty * off, y + tx * off
        pale = rng.uniform() < 0.4
        add(_rect(cx, cy, float(rng.uniform(0.8, 2.5)), float(rng.uniform(0.4, 1.3)),
                  math.atan2(ty, tx)), "road-patch-pale" if pale else "road-patch")  # fmt: skip
    for _ in range(int(rng.poisson(length / MANHOLE_EVERY_M))):
        x, y, tx, ty = _frame(ln, float(rng.uniform(0, length)))
        off = float(rng.choice([-half / 2.0, half / 2.0]) + rng.uniform(-0.5, 0.5))
        cx, cy = x - ty * off, y + tx * off
        for turn in (0.0, math.pi / 4):  # two squares make an octagon
            add(_rect(cx, cy, 0.35, 0.35, math.atan2(ty, tx) + turn), "manhole")
    for _ in range(int(rng.poisson(length / CRACK_EVERY_M))):
        x, y, tx, ty = _frame(ln, float(rng.uniform(0, length)))
        off = float(rng.uniform(-half + 0.5, half - 0.5))
        px, py = x - ty * off, y + tx * off
        heading = float(rng.uniform(0, 2 * math.pi))
        for _step in range(int(rng.integers(6, 13))):
            heading += float(rng.normal(0.0, 0.5))
            seg = float(rng.uniform(0.4, 0.9))
            nx, ny = px + seg * math.cos(heading), py + seg * math.sin(heading)
            if Point(nx, ny).distance(ln) > half - 0.2:  # a crack ends at the road edge
                break
            mx, my = (px + nx) / 2.0, (py + ny) / 2.0
            add(_rect(mx, my, seg / 2.0 + 0.02, 0.02, heading), "road-crack")
            px, py = nx, ny
    if style.kerb:
        _edge_wear(ln, half, style, rng, add)
    return parts


def _edge_wear(ln: LineString, half: float, style: Style, rng: Any, add: Any) -> None:
    """Wear on the kerb and pavement of one road: dirt up the kerb face, scuffs on its top and,
    where there is a raised pavement, stains, cracks, missing pavers and weeds in the joint."""
    length = ln.length
    for side in (-1.0, 1.0):
        s = 0.0
        while s + STEP_M <= length:  # the road-side face of the kerb and its top, piece by piece
            if rng.uniform() < 0.7:
                face = _quad(ln, s, s + STEP_M, side * (half - KERB_GRIME_M), side * half)
                add(face, "kerb-grime", base=0.0, height=KERB_HEIGHT_M)
            if rng.uniform() < 0.35:
                a = s + float(rng.uniform(0.0, STEP_M * 0.5))
                b = a + float(rng.uniform(0.4, 1.0))
                top = _quad(
                    ln, a, min(b, s + STEP_M), side * (half + 0.03), side * (half + KERB_M - 0.03)
                )
                add(top, "kerb-scuff", base=KERB_HEIGHT_M)
            s += STEP_M
        if style.pavement_m <= 0:
            continue
        near, far = half + KERB_M, half + KERB_M + style.pavement_m
        for _ in range(int(rng.poisson(length / PAVEMENT_STAIN_EVERY_M))):  # stains
            s0 = float(rng.uniform(0, max(length - 2.0, 0.1)))
            w0 = float(rng.uniform(near + 0.1, far - 0.7))
            w1 = min(w0 + float(rng.uniform(0.4, 1.4)), far - 0.05)  # never past the pavement edge
            patch = _quad(ln, s0, s0 + float(rng.uniform(0.6, 2.2)), side * w0, side * w1)
            add(patch, "pavement-stain", base=KERB_HEIGHT_M)
        for _ in range(int(rng.poisson(length / PAVEMENT_HOLE_EVERY_M))):  # a missing paver
            s0 = float(rng.uniform(0, max(length - 1.0, 0.1)))
            w0 = float(rng.uniform(near + 0.1, far - 0.5))
            add(
                _quad(ln, s0, s0 + 0.2, side * w0, side * (w0 + 0.2)),
                "pavement-hole",
                base=KERB_HEIGHT_M,
            )
        for _ in range(
            int(rng.poisson(length / PAVEMENT_CRACK_EVERY_M))
        ):  # a crack across the joints
            s0 = float(rng.uniform(0, max(length - 2.5, 0.1)))
            w0 = float(rng.uniform(near + 0.1, far - 0.1))
            for _step in range(int(rng.integers(4, 9))):
                ds, dw = float(rng.uniform(0.1, 0.4)), float(rng.normal(0.0, 0.15))
                w1 = min(max(w0 + dw, near + 0.05), far - 0.05)
                add(
                    _quad(ln, s0, s0 + ds, side * min(w0, w1), side * (max(w0, w1) + 0.03)),
                    "pavement-crack",
                    base=KERB_HEIGHT_M,
                )
                s0, w0 = s0 + ds, w1
        for _ in range(
            int(rng.poisson(length / WEED_EVERY_M))
        ):  # weeds where the pavement meets the kerb
            s0 = float(rng.uniform(0, max(length - 0.3, 0.1)))
            w0 = near + float(rng.uniform(0.0, 0.15))
            add(
                _quad(ln, s0, s0 + float(rng.uniform(0.1, 0.3)), side * w0, side * (w0 + 0.12)),
                "weed",
                base=KERB_HEIGHT_M,
                height=0.06,
            )


@dataclass(frozen=True)
class Zebra:
    """A painted crossing: where it is, which way the road runs and how far it spans."""

    x: float
    y: float
    tx: float  # unit tangent of the road it crosses
    ty: float
    road_width_m: float
    road_class: str
    depth_m: float = ZEBRA_DEPTH_M


def _zebra_sites(paved: Sequence[RoadLine], lines: Sequence[LineString]) -> list[tuple[int, float]]:
    """(road index, distance along it) of every crossing: one on each approach to a junction
    that has an arterial in it."""
    sites: list[tuple[int, float]] = []
    for i in range(len(paved)):
        for j in range(i + 1, len(paved)):
            if "arterial" not in (paved[i].road_class, paved[j].road_class):
                continue
            meet = lines[i].intersection(lines[j])
            if meet.is_empty or meet.geom_type != "Point":
                continue
            for a, b in ((i, j), (j, i)):  # a crossing on road a, beside the junction with b
                s_mid = lines[a].project(meet)
                back = paved[b].width_m / 2.0 + 2.0 + ZEBRA_DEPTH_M / 2.0
                for s in (s_mid - back, s_mid + back):
                    if s - ZEBRA_DEPTH_M / 2 < 0 or s + ZEBRA_DEPTH_M / 2 > lines[a].length:
                        continue
                    sites.append((a, s))
    return sites


def zebra_crossings(roads: Sequence[RoadLine], biome: str) -> list[Zebra]:
    """The crossings ``build`` paints for ``roads`` in ``biome`` (none if its style has none)."""
    style = STYLES.get(biome)
    if style is None or not style.zebra:
        return []
    paved = [r for r in roads if _paved(r)]
    lines = [LineString(r.xy) for r in paved]
    out: list[Zebra] = []
    seen: set[tuple[int, int]] = set()
    for a, s in _zebra_sites(paved, lines):
        x, y, tx, ty = _frame(lines[a], s)
        if (round(x * 4), round(y * 4)) in seen:
            continue  # painted twice where two side roads meet one road at the same spot
        seen.add((round(x * 4), round(y * 4)))
        out.append(Zebra(x, y, tx, ty, paved[a].width_m,
                         paved[a].road_class))  # fmt: skip
    return out


def _zebras(paved: Sequence[RoadLine], lines: Sequence[LineString]) -> list[Part]:
    parts: list[Part] = []
    for a, s in _zebra_sites(paved, lines):
        span = paved[a].width_m / 2.0 - 0.8
        off = -span
        while off + ZEBRA_STRIPE_M <= span:
            q = _quad(
                lines[a], s - ZEBRA_DEPTH_M / 2, s + ZEBRA_DEPTH_M / 2, off, off + ZEBRA_STRIPE_M
            )
            parts.append((q, 0.0, PAINT_M, "line-white"))
            off += ZEBRA_PITCH_M
    return parts


_BOX = np.array(
    [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
     [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]]
)  # fmt: skip


def pack(parts: Sequence[Part]) -> dict[str, Any]:
    """Arrays for Blender, laid out like ``compounds.pack``: a box and a material per part."""
    names = list(MATERIALS)
    materials = [[n, list(MATERIALS[n][0]), MATERIALS[n][1], MATERIALS[n][2]] for n in names]
    if not parts:
        return {
            "vertices": np.zeros((0, 3), "float32"), "faces": np.zeros((0, 3), "int32"),
            "face_material": np.zeros(0, "int16"), "face_owner": np.zeros(0, "int32"),
            "materials": materials,
        }  # fmt: skip
    verts, faces, mats = [], [], []
    for k, (quad, base, top, material) in enumerate(parts):
        box = [(x, y, base) for x, y in quad] + [(x, y, top) for x, y in quad]
        verts.append(np.asarray(box, dtype="float32"))
        faces.append(_BOX.astype("int32") + 8 * k)
        mats.append(np.full(len(_BOX), names.index(material), dtype="int16"))
    return {
        "vertices": np.vstack(verts), "faces": np.vstack(faces),
        "face_material": np.concatenate(mats),
        "face_owner": np.zeros(len(_BOX) * len(parts), dtype="int32"),
        "materials": materials,
    }  # fmt: skip


__all__ = ["MATERIALS", "STYLES", "RoadLine", "Style", "build", "pack"]
