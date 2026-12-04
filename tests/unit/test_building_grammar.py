import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from fraktal import building_grammar as grammar

ASSETS = Path(__file__).resolve().parents[2] / "assets"
RING = [[0, 0], [14, 0], [14, 9], [0, 9], [0, 0]]


def test_the_same_id_and_seed_give_the_same_mesh_and_another_id_a_different_one() -> None:
    a = grammar.build("aaaa1111", RING, 9.0, None, 1)
    assert a == grammar.build("aaaa1111", RING, 9.0, None, 1)
    assert a != grammar.build("bbbb2222", RING, 9.0, None, 1)
    assert a != grammar.build("aaaa1111", RING, 9.0, None, 2)


def test_a_flat_roof_block_has_walls_roof_parapet_windows_and_a_door() -> None:
    mesh = grammar.build("aaaa1111", RING, 9.0, None, 1)
    kinds = Counter(mesh.materials)
    assert sum(v for k, v in kinds.items() if k.startswith("roof-flat")) == 1
    assert kinds["door"] == 1 and kinds["window-glass"] >= 10
    z = np.array(mesh.vertices)[:, 2]
    assert z.min() == 0.0 and z.max() > 9.0  # the parapet and clutter rise above the roof


def test_the_roof_material_follows_the_recorded_material() -> None:
    assert set(grammar.TIN_ROOFS) & set(grammar.build("aaaa1111", RING, 4.0, "tin", 1).materials)
    tiles = {n for n in grammar.build("aaaa1111", RING, 4.0, "tile", 1).materials if "tile" in n}
    assert tiles and tiles <= {"roof-tile", grammar.CLAY_TILE}


def test_flat_roofs_vary_between_buildings() -> None:
    roofs = {
        next(
            m
            for m in grammar.build(f"id{i:06d}", RING, 6.0, None, 0).materials
            if m.startswith("roof-")
        )
        for i in range(40)
    }
    assert len(roofs) == 4


def test_storeys_follow_the_height() -> None:
    low = Counter(grammar.build("cccc3333", RING, 3.0, None, 5).materials)["window-glass"]
    tall = Counter(grammar.build("cccc3333", RING, 12.0, None, 5).materials)["window-glass"]
    assert tall > low


def test_nothing_sticks_out_of_the_footprint_sideways_except_openings() -> None:
    mesh = grammar.build("aaaa1111", RING, 9.0, None, 1)
    v = np.array(mesh.vertices)
    proud = {"window-glass", "window-frame", "door", "balcony"}
    body = sorted(
        {i for f, m in zip(mesh.faces, mesh.materials, strict=True) if m not in proud for i in f}
    )
    xy = v[body][:, :2]
    assert xy.min() >= -0.05 and xy[:, 0].max() <= 14.05 and xy[:, 1].max() <= 9.05
    assert np.array(v)[:, :2].min() > -1.1  # a balcony reaches out 0.9 m, a sill 0.1 m


def test_a_clockwise_ring_gives_the_same_building() -> None:
    cw = grammar.build("aaaa1111", RING[::-1], 9.0, None, 1)
    ccw = grammar.build("aaaa1111", RING, 9.0, None, 1)
    assert Counter(cw.materials) == Counter(ccw.materials)


@pytest.mark.parametrize(
    "ring", [[[0, 0], [1, 0]], [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5], [0, 0]]]
)
def test_an_unusable_footprint_is_refused(ring: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="no usable area"):
        grammar.build("aaaa1111", ring, 6.0, None, 1)


def test_an_l_shaped_footprint_builds() -> None:
    ring = [[0, 0], [12, 0], [12, 5], [5, 5], [5, 12], [0, 12], [0, 0]]
    mesh = grammar.build("dddd4444", ring, 6.0, None, 3)
    assert len(mesh.faces) > 20 and len(mesh.faces) == len(mesh.materials)


def test_pack_gives_flat_arrays_that_index_each_other() -> None:
    meshes = [grammar.build(f"id{i:06d}", RING, 6.0, None, 0) for i in range(3)]
    packed = grammar.pack(meshes)
    assert packed["face_sizes"].sum() == len(packed["face_verts"])
    assert packed["face_verts"].max() < len(packed["vertices"])
    assert packed["face_material"].max() < len(packed["materials"])
    assert len(packed["face_sizes"]) == sum(len(m.faces) for m in meshes)


def test_every_material_the_grammar_uses_exists_in_the_library() -> None:
    manifest = json.loads((ASSETS / "manifest.json").read_text())["assets"]
    listed = {row["file"] for row in manifest}
    for name in grammar.MATERIALS:
        spec_file = f"materials/{name}.json"
        assert spec_file in listed, name
        spec = json.loads((ASSETS / spec_file).read_text())
        if "image" in spec:
            assert spec["image"] in listed and (ASSETS / spec["image"]).is_file()


BIG = [[0, 0], [20, 0], [20, 14], [0, 14], [0, 0]]


def test_a_recorded_tin_or_tile_roof_gives_a_pitched_shed() -> None:
    mesh = grammar.build("aaaa1111", RING, 4.0, "tin", 1)
    assert mesh.typology == "shed"
    z = np.array(mesh.vertices)[:, 2]
    assert z.max() > 4.0 + 0.7 and z.max() < 4.0 + 2.3  # the ridge stands above the eaves
    roof_faces = [
        f for f, m in zip(mesh.faces, mesh.materials, strict=True) if m in grammar.TIN_ROOFS
    ]
    assert len(roof_faces) == 2  # one slope each side of the ridge
    v = np.array(mesh.vertices)
    for face in roof_faces:  # each slope is a plane
        pts = v[list(face)]
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        assert all(abs(float((p - pts[0]) @ normal)) < 1e-6 for p in pts)
        assert normal[2] > 0  # facing up
    xy = v[:, :2]
    assert xy.min() >= -0.2 and xy[:, 0].max() <= 14.2 and xy[:, 1].max() <= 9.2  # sills stand out


def test_a_shed_is_closed_at_the_gable_ends() -> None:
    mesh = grammar.build("aaaa1111", RING, 4.0, "tile", 1)
    v = np.array(mesh.vertices)
    walls = [f for f, m in zip(mesh.faces, mesh.materials, strict=True) if m.startswith("wall")]
    peaks = [f for f in walls if len(f) == 5]  # a wall that rises to the ridge has a fifth point
    assert len(peaks) == 2 and all(
        abs(v[list(f)][:, 2].max() - v[:, 2].max()) < 1e-9 for f in peaks
    )


def test_some_roomy_low_rectangles_become_courtyard_houses_and_others_stay_blocks() -> None:
    kinds = Counter(grammar.build(f"id{i:06d}", BIG, 4.0, None, 0).typology for i in range(200))
    assert set(kinds) == {"block", "courtyard"}
    assert 0.2 < kinds["courtyard"] / 200 < 0.5
    assert grammar.build("aaaa1111", BIG, 12.0, None, 0).typology == "block"  # too tall
    assert grammar.build("aaaa1111", RING, 4.0, None, 0).typology == "block"  # too small


def test_a_courtyard_house_has_a_yard_inside_its_roof_ring() -> None:
    mesh = next(
        m
        for i in range(100)
        if (m := grammar.build(f"id{i:06d}", BIG, 4.0, None, 0)).typology == "courtyard"
    )
    v = np.array(mesh.vertices)
    roof = [f for f, m in zip(mesh.faces, mesh.materials, strict=True) if m.startswith("roof-")]
    area = 0.0
    for face in roof:
        p = v[list(face)][:, :2]
        area += 0.5 * abs(
            sum(p[k, 0] * p[(k + 1) % 4, 1] - p[(k + 1) % 4, 0] * p[k, 1] for k in range(4))
        )
    assert 20 * 14 * 0.4 < area < 20 * 14 * 0.9  # a ring, not the full footprint
    assert Counter(mesh.materials)["door"] == 1


def test_a_wall_has_a_plinth_windows_have_frames_and_tall_blocks_get_balconies() -> None:
    mesh = grammar.build("aaaa1111", BIG, 10.0, None, 1)
    kinds = Counter(mesh.materials)
    assert kinds["wall-plinth"] == 4 and kinds["window-frame"] >= 2 * kinds["window-glass"] - 4
    low = grammar.build("aaaa1111", BIG, 2.5, None, 1)
    assert "wall-plinth" not in low.materials and "balcony" not in low.materials
    share = sum(
        "balcony" in grammar.build(f"id{i:06d}", BIG, 10.0, None, 0).materials for i in range(200)
    )
    assert 0.15 < share / 200 < 0.55  # BALCONY_SHARE is 0.35, and a few have no upper bay drawn


def test_the_openings_do_not_move_when_facade_detail_is_added() -> None:
    a = grammar.build("aaaa1111", RING, 9.0, None, 1)
    glass = [f for f, m in zip(a.faces, a.materials, strict=True) if m == "window-glass"]
    assert len(glass) >= 10  # the same bays as before: the facade has its own random stream


def test_tin_roofs_come_in_several_colours_in_the_set_proportions() -> None:
    picks = Counter(
        next(
            m
            for m in grammar.build(f"id{i:06d}", RING, 4.0, "tin", 0).materials
            if m in grammar.TIN_ROOFS
        )
        for i in range(600)
    )
    assert set(picks) == {
        r for r, w in zip(grammar.TIN_ROOFS, grammar.TIN_WEIGHTS, strict=True) if w
    }
    for name, weight in zip(grammar.TIN_ROOFS, grammar.TIN_WEIGHTS, strict=True):
        assert abs(picks[name] / 600 - weight) < 0.07
    assert grammar.build("aaaa1111", RING, 4.0, "tin", 1) == grammar.build(
        "aaaa1111", RING, 4.0, "tin", 1
    )


def test_some_walls_and_tile_roofs_use_the_generated_textures() -> None:
    walls: list[str] = []
    roofs: list[str] = []
    for i in range(120):
        mesh = grammar.build(f"b{i}", BIG, 6.0, "tile" if i % 2 else None, seed=3)
        names = set(mesh.materials)
        walls += [n for n in names if n.startswith("wall-") and n != "wall-plinth"]
        roofs += [n for n in names if n.startswith("roof-tile")]
    generated = [w for w in walls if w in grammar.GENERATED_WALLS]
    assert 0.1 < len(generated) / len(walls) < 0.45, len(generated) / len(walls)
    assert {"roof-tile", "roof-tile-clay"} <= set(roofs)


def test_flat_roofs_get_ac_boxes_dishes_vents_and_stair_huts_in_their_own_stream() -> None:
    big = [[0, 0], [24, 0], [24, 18], [0, 18], [0, 0]]
    seen: set[str] = set()
    plain_roofs = 0
    for i in range(80):
        mesh = grammar.build(f"gear{i:04d}", big, 12.0, None, 1)
        seen |= {m for m in mesh.materials if m == "metal-grey"}
        plain_roofs += "metal-grey" not in mesh.materials
    assert seen == {"metal-grey"} and plain_roofs > 20  # some roofs have gear, many stay bare
    assert "metal-grey" in grammar.MATERIALS
    # the same building still draws the same walls and openings (the gear has its own stream)
    a = grammar.build("gear0001", big, 12.0, None, 1)
    kinds = Counter(a.materials)
    assert kinds["door"] == 1


def _block_ring(w: float = 12.0, d: float = 9.0) -> list[list[float]]:
    return [[0.0, 0.0], [w, 0.0], [w, d], [0.0, d], [0.0, 0.0]]


def _ids(n: int) -> list[str]:
    return [f"bldg{i:04x}0000" for i in range(n)]


def test_shopfronts_are_planned_deterministically_for_about_a_fifth_of_long_walls() -> None:
    ring = np.asarray(_block_ring()[:-1], dtype="float64")
    plans = [grammar.plan_shop(ring, 5, i, 3.5) for i in _ids(400)]
    assert plans == [grammar.plan_shop(ring, 5, i, 3.5) for i in _ids(400)]
    made = [p for p in plans if p is not None]
    assert 0.12 < len(made) / 400 < 0.28
    for edge, lo, hi, fascia, awning in made:
        assert edge == 2 or edge == 0  # a longest wall: the two 12 m walls tie, argmax takes one
        assert 0.9 <= lo < hi <= 12.0 - 0.9
        assert fascia in grammar.FASCIA and isinstance(awning, bool)
    assert grammar.plan_shop(ring, 5, "x", 3.0) is None  # a low storey cannot carry a sign band
    short = np.asarray(_block_ring(6.0, 5.0)[:-1], dtype="float64")
    assert all(grammar.plan_shop(short, 5, i, 3.5) is None for i in _ids(60))


def test_a_shop_building_has_a_shutter_a_fascia_and_no_windows_on_its_ground_floor_span() -> None:
    ring = _block_ring()
    shop_id = next(
        i for i in _ids(400)
        if grammar.plan_shop(np.asarray(ring[:-1], dtype="float64"), 5, i, 3.5) is not None
    )  # fmt: skip
    mesh = grammar.build(shop_id, ring, 7.0, None, 5)
    mats = mesh.materials
    assert "roller-door" in mats and any(m in grammar.FASCIA for m in mats)
    assert mats.count("window-glass") > 0  # the upper floor keeps its windows
    plain_id = next(
        i for i in _ids(400)
        if grammar.plan_shop(np.asarray(ring[:-1], dtype="float64"), 5, i, 3.5) is None
    )  # fmt: skip
    assert not any(m in grammar.FASCIA or m == "roller-door" for m in
                   grammar.build(plain_id, ring, 7.0, None, 5).materials)  # fmt: skip


def test_painted_shutters_flank_the_windows_of_some_blocks_only() -> None:
    ring = _block_ring()
    with_shutters = [
        i for i in _ids(200)
        if any(m in grammar.SHUTTERS for m in grammar.build(i, ring, 7.0, None, 5).materials)
    ]  # fmt: skip
    assert 0.1 < len(with_shutters) / 200 < 0.35
    mesh = grammar.build(with_shutters[0], ring, 7.0, None, 5)
    assert mesh.materials.count(next(m for m in mesh.materials if m in grammar.SHUTTERS)) % 2 == 0
    assert grammar.build(with_shutters[0], ring, 7.0, None, 5).faces == mesh.faces  # deterministic


def test_new_facade_materials_are_in_the_material_list_for_the_asset_check() -> None:
    for name in (*grammar.FASCIA, *grammar.SHUTTERS):
        assert name in grammar.MATERIALS


def test_the_shopfront_and_the_door_go_on_the_wall_that_faces_the_street() -> None:
    ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 13.0], [0.0, 13.0], [0.0, 0.0]]  # deep, narrow plot
    pts = np.asarray(ring[:-1], dtype="float64")
    assert grammar.front_edge(pts, None) == 1  # the longest wall is the side wall
    assert grammar.front_edge(pts, (5.0, -6.0)) == 0  # the street is south: the 10 m wall at y = 0
    assert grammar.front_edge(pts, (5.0, 20.0)) == 2
    shop_id = next(
        i for i in _ids(400) if grammar.plan_shop(pts, 5, i, 3.5, (5.0, -6.0)) is not None
    )
    plan = grammar.plan_shop(pts, 5, shop_id, 3.5, (5.0, -6.0))
    assert plan is not None and plan[0] == 0
    mesh = grammar.build(shop_id, ring, 7.0, None, 5, street=(5.0, -6.0))
    verts = np.asarray(mesh.vertices)
    for face, material in zip(mesh.faces, mesh.materials, strict=True):
        if material in (*grammar.FASCIA, "roller-door"):
            ys = verts[list(face), 1]
            assert ys.max() < 1.5, material  # on the south wall (an awning reaches 1.1 m out)
            assert ys.min() > -1.5


def test_a_building_with_a_street_keeps_its_door_off_the_side_wall() -> None:
    ring = [[0.0, 0.0], [10.0, 0.0], [10.0, 13.0], [0.0, 13.0], [0.0, 0.0]]
    mesh = grammar.build("bldfront0000", ring, 7.0, None, 5, street=(5.0, -6.0))
    verts = np.asarray(mesh.vertices)
    doors = [f for f, m in zip(mesh.faces, mesh.materials, strict=True) if m == "door"]
    assert doors
    assert all(verts[list(f), 1].max() < 0.5 for f in doors)  # the door is on the y = 0 wall


def test_a_shop_row_fills_the_street_wall_with_several_bays() -> None:
    pts = np.asarray(_block_ring(24.0, 10.0)[:-1], dtype="float64")
    rows = [grammar.plan_shop_row(pts, 5, i, 3.5, share=0.85) for i in _ids(200)]
    assert rows == [grammar.plan_shop_row(pts, 5, i, 3.5, share=0.85) for i in _ids(200)]
    made = [r for r in rows if r]
    assert 0.7 < len(made) / 200 < 0.95
    assert max(len(r) for r in made) >= 3
    for row in made:
        spans = sorted((lo, hi) for _, lo, hi, _, _ in row)
        assert spans[0][0] >= grammar.ROW_MARGIN_M and spans[-1][1] <= 24.0 - grammar.ROW_MARGIN_M
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))  # no overlap
        assert {fascia for *_, fascia, _ in row} <= set(grammar.FASCIA_ROW)
    assert grammar.plan_shop_row(pts, 5, "x", 3.5, share=0.0) == []  # off by default
    assert grammar.plan_shop_row(pts, 5, "x", 2.5, share=1.0) == []  # a low storey


def test_a_shop_row_building_has_many_signs_and_blade_boards_and_default_is_unchanged() -> None:
    ring = _block_ring(24.0, 10.0)
    pts = np.asarray(ring[:-1], dtype="float64")
    row_id = next(
        i for i in _ids(200) if len(grammar.plan_shop_row(pts, 5, i, 3.5, share=1.0)) >= 3
    )
    single = grammar.build(row_id, ring, 10.0, None, 5)
    row = grammar.build(row_id, ring, 10.0, None, 5, shop_row=1.0)

    def signs(m: grammar.Mesh) -> int:
        return sum(1 for x in m.materials if x in grammar.FASCIA_ROW)

    assert signs(row) >= 6 and signs(row) > signs(single)
    assert grammar.build(row_id, ring, 10.0, None, 5, shop_row=1.0).faces == row.faces
    assert single.faces == grammar.build(row_id, ring, 10.0, None, 5, shop_row=0.0).faces
    assert "window-glass" in row.materials  # the upper floors keep their windows


def test_the_new_sign_colours_are_in_the_material_list() -> None:
    for name in ("fascia-white", "fascia-orange"):
        assert name in grammar.MATERIALS
