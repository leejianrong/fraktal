import numpy as np

from fraktal.ground_soil import BIOME_SOIL, DEFAULT_SOIL, apply_soil, soil_style

SIDE = 200


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    surface = np.full((SIDE, SIDE), 30, dtype="uint8")  # grass
    surface[:, :40] = 10  # trees
    surface[:40, 100:] = 80  # water
    ground = np.full((SIDE, SIDE, 3), (0.5, 0.65, 0.3), dtype="float32")
    return ground, surface


def test_deterministic_and_seed_changes_it() -> None:
    ground, surface = _inputs()
    a = apply_soil(ground, surface, 3, 0.5, DEFAULT_SOIL)
    b = apply_soil(ground, surface, 3, 0.5, DEFAULT_SOIL)
    c = apply_soil(ground, surface, 4, 0.5, DEFAULT_SOIL)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_only_soil_capable_ground_changes() -> None:
    ground, surface = _inputs()
    out = apply_soil(ground, surface, 1, 0.5, DEFAULT_SOIL)
    untouched = ~np.isin(surface, (20, 30, 40))
    assert np.array_equal(out[untouched], ground[untouched])
    assert not np.array_equal(out[~untouched], ground[~untouched])


def test_share_of_soil_matches_the_style() -> None:
    ground, surface = _inputs()
    style = DEFAULT_SOIL
    out = apply_soil(ground, surface, 2, 0.5, style)
    capable = np.isin(surface, (20, 30, 40))
    red_over_green = out[..., 0] > out[..., 1]  # soil is redder than green; the grass is not
    assert abs(red_over_green[capable].mean() - style.share) < 0.08


def test_edges_are_crisp_not_blurred() -> None:
    ground, surface = _inputs()
    out = apply_soil(ground, surface, 5, 0.5, DEFAULT_SOIL)
    capable = np.isin(surface, (20, 30, 40))
    redness = out[..., 0] - out[..., 1]  # grass about -0.065, soil above 0.14; between is mixed
    mixed = (redness > -0.03) & (redness < 0.12) & capable
    assert mixed[capable].mean() < 0.12


def test_every_biome_has_a_style_and_unknown_falls_back() -> None:
    assert all(0 < s.share < 1 for s in BIOME_SOIL.values())
    assert soil_style("no-such-biome") is DEFAULT_SOIL


def test_khartoum_is_tan_and_mostly_soil() -> None:
    style = soil_style("khartoum")
    r, g, b = style.soil_a
    assert r > g > b and 0.5 < r < 0.75 and r - b > 0.2  # red-brown earth, not pale cream
    assert style.share >= 0.7


def test_a_seeded_tile_may_draw_another_earth_tone_and_no_seed_keeps_the_base() -> None:
    base = soil_style("khartoum")
    assert soil_style("khartoum", None) is base
    tones = {soil_style("khartoum", seed).soil_a for seed in range(80)}
    assert base.soil_a in tones and len(tones) >= 3  # the base and at least two others
    for seed in range(20):
        drawn = soil_style("khartoum", seed)
        assert drawn.share == base.share and drawn.speckle == base.speckle  # only the colour moves
        assert drawn == soil_style("khartoum", seed)


def test_oil_palm_paddy_and_mangrove_each_have_their_own_ground() -> None:
    palm, paddy, coast = (
        soil_style(b) for b in ("oil_palm_plantation", "paddy_terraces", "mangrove_coast")
    )
    assert palm.bare_is_soil and paddy.bare_is_soil and coast.bare_is_soil
    assert len({palm.soil_a, paddy.soil_a, coast.soil_a}) == 3
    for seed in range(30):  # mud stays mud: no tone draw for the wet biomes
        assert soil_style("paddy_terraces", seed).soil_a == paddy.soil_a
        assert soil_style("mangrove_coast", seed).soil_a == coast.soil_a
    assert sum(soil_style("paddy_terraces", 1).soil_a) < sum(palm.soil_a)  # darker than the earth


def test_sealed_city_streets_take_asphalt_and_other_biomes_keep_their_road() -> None:
    import pytest

    from fraktal import ground_soil
    from fraktal.render import ROAD_ARTERIAL, ROAD_LOCAL

    surface = np.array([[ROAD_LOCAL, ROAD_ARTERIAL], [30, ROAD_LOCAL]], dtype="uint8")
    ground = np.full((2, 2, 3), 0.6, dtype="float32")
    sealed = ground_soil.seal_streets(ground, surface, "manila_quezon", ROAD_LOCAL)
    assert sealed[0, 0] == pytest.approx(np.array(ground_soil.SEALED_LOCAL_RGB) / 255.0)
    assert sealed[1, 1] == pytest.approx(sealed[0, 0])
    assert (sealed[0, 1] == 0.6).all() and (sealed[1, 0] == 0.6).all()  # arterial, grass: unchanged
    assert ground_soil.seal_streets(ground, surface, "khartoum", ROAD_LOCAL) is ground
    assert max(ground_soil.SEALED_LOCAL_RGB) / 255.0 < 0.4  # darker than the dusty street colour


def test_planned_subdivisions_have_sealed_streets() -> None:
    from fraktal import ground_soil

    assert {"planned_suburb", "planned_cul_de_sac"} <= set(ground_soil.SEALED_STREETS)


def test_paved_biomes_get_a_kerb_and_pavement_beside_the_road_only() -> None:
    from fraktal import ground_soil

    surface = np.full((60, 60), 30, dtype="uint8")
    surface[:, 28:32] = 201  # a 4 m road at 1 m cells
    building = np.zeros((60, 60), dtype="uint8")
    building[10:14, 33:40] = 1
    ground = np.full((60, 60, 3), 0.4, dtype="float32")
    out = ground_soil.pavements(ground, surface, building, "planned_suburb", 1.0, (201, 202))
    pave = np.array(ground_soil.PAVEMENT_RGB) / 255.0
    kerb = np.array(ground_soil.KERB_RGB) / 255.0
    assert np.allclose(out[40, 32], kerb) and np.allclose(out[40, 33], pave)
    assert np.allclose(out[40, 5], ground[40, 5]) and np.allclose(out[40, 30], ground[40, 30])
    assert np.allclose(out[11, 34], ground[11, 34])  # a footprint is left alone
    assert ground_soil.pavements(ground, surface, building, "khartoum", 1.0, (201, 202)) is ground


def test_planned_subdivisions_get_near_black_asphalt_on_local_and_arterial_roads() -> None:
    from fraktal.ground_soil import DARK_ASPHALT_RGB, seal_streets

    ground = np.full((4, 4, 3), 0.7, dtype="float32")
    surface = np.zeros((4, 4), dtype="uint8")
    surface[0], surface[1] = 201, 202
    out = seal_streets(ground, surface, "planned_suburb", 201, 202)
    assert np.allclose(out[0, 0], np.array(DARK_ASPHALT_RGB) / 255.0)
    assert np.allclose(out[1, 0], np.array(DARK_ASPHALT_RGB) / 255.0)
    assert np.allclose(out[2, 0], 0.7)
    city = seal_streets(ground, surface, "manila_quezon", 201, 202)  # cities keep the old grey
    assert city[0, 0, 0] > 0.3 and np.allclose(city[1, 0], 0.7)


def _street() -> tuple[np.ndarray, np.ndarray]:
    surface = np.full((SIDE, SIDE), 30, dtype="uint8")
    surface[90:110, :] = 202  # a 10 m arterial at 0.5 m cells
    ground = np.full((SIDE, SIDE, 3), (0.5, 0.65, 0.3), dtype="float32")
    ground[surface == 202] = (0.33, 0.32, 0.32)
    return ground, surface


def test_road_grain_mottles_only_the_road_in_listed_biomes() -> None:
    from fraktal.ground_soil import road_grain

    ground, surface = _street()
    out = road_grain(ground, surface, "manila_quezon", 3, 0.5, (201, 202))
    road = surface == 202
    assert np.array_equal(out[~road], ground[~road])
    assert out[road].std() > ground[road].std() + 0.01
    assert abs(float(out[road].mean()) - float(ground[road].mean())) < 0.02  # grain, not a tint
    assert np.array_equal(out, road_grain(ground, surface, "manila_quezon", 3, 0.5, (201, 202)))
    assert np.array_equal(road_grain(ground, surface, "dense_urban", 3, 0.5, (201, 202)), ground)


def test_verge_dust_wears_a_ragged_strip_beside_the_road_only() -> None:
    from fraktal.ground_soil import verge_dust

    ground, surface = _street()
    out = verge_dust(ground, surface, "manila_quezon", 3, 0.5, (201, 202))
    changed = (out != ground).any(axis=-1)
    assert not changed[surface == 202].any()  # the carriageway is untouched
    rows = np.where(changed.any(axis=1))[0]
    assert rows.min() >= 90 - 12 and rows.max() <= 110 + 12  # within about 6 m of the edge
    assert changed[80:90].mean() > 0.2 and changed[60:70].mean() == 0  # a strip, not the lawn
    assert np.array_equal(verge_dust(ground, surface, "dense_urban", 3, 0.5, (201, 202)), ground)


def test_surface_kind_marks_road_cells_only_for_textured_biomes() -> None:
    from fraktal.ground_soil import surface_kind

    _, surface = _street()
    kind = surface_kind(surface, "manila_quezon", (201, 202))
    assert kind.dtype == np.uint8
    assert (kind == 1).sum() == (surface == 202).sum() and kind[surface != 202].max() == 0
    assert surface_kind(surface, "dense_urban", (201, 202)).max() == 0
