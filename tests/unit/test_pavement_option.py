"""Pavement as a dataset option: a share of roads and a width, per render (FRK-186)."""

from pathlib import Path
from typing import Any

from fraktal import biomes, camera, markings
from fraktal.blender_export import export_scene
from fraktal.procedural import generate_world

NONE = camera.obstacles([], [])
ROADS = [markings.RoadLine([(0, y), (80, y)], 10.0, "local") for y in range(0, 600, 50)]


def _count(parts: list[markings.Part], material: str) -> int:
    return sum(1 for p in parts if p[3] == material)


def _paved_roads(parts: list[markings.Part]) -> set[int]:
    return {round(sum(v[1] for v in q) / 4 / 50) for q, _, _, m in parts if m == "pavement"}


def _build(**options: Any) -> list[markings.Part]:
    return markings.build(ROADS, NONE, "nairobi_centre", 7, **options)


def test_default_is_the_citys_pavement_on_every_road() -> None:
    assert _paved_roads(_build()) == set(range(len(ROADS)))
    assert _build() == _build(pavement_share=1.0, pavement_m=None)


def test_share_zero_gives_streets_without_pavement_but_with_kerbs() -> None:
    parts = _build(pavement_share=0.0)
    assert _count(parts, "pavement") == 0 and _count(parts, "kerb") > 0
    assert _count(parts, "pavement-crack") == 0  # no wear on a pavement that is not there


def test_a_share_mixes_roads_with_and_without_and_is_deterministic() -> None:
    parts = _build(pavement_share=0.5)
    paved = _paved_roads(parts)
    assert 0 < len(paved) < len(ROADS)
    assert parts == _build(pavement_share=0.5)
    assert paved != _paved_roads(
        markings.build(ROADS, NONE, "nairobi_centre", 8, pavement_share=0.5)
    )


def test_width_overrides_the_citys_and_zero_turns_it_off() -> None:
    def reach(width: float) -> float:
        road = [ROADS[0]]
        parts = markings.build(road, NONE, "nairobi_centre", 7, pavement_m=width)
        return max(abs(v[1]) for q, _, _, m in parts if m == "pavement" for v in q)

    assert reach(4.0) > reach(1.0) > 5.0  # beyond the half width of 5 m
    assert _count(_build(pavement_m=0.0), "pavement") == 0


def test_a_biome_without_a_style_still_gets_nothing() -> None:
    assert markings.build(ROADS, NONE, "dense_urban", 7, pavement_share=1.0, pavement_m=3.0) == []


def test_the_export_records_the_option(tmp_path: Path) -> None:
    centre = (32.55, 15.64)
    world = tmp_path / "w"
    generate_world(world, centre, 3, biomes.resolve("manila_quezon", {"size_m": 1000.0}))
    full = export_scene(world, tmp_path / "a", centre, 300.0, 1.0)
    none = export_scene(world, tmp_path / "b", centre, 300.0, 1.0, pavement_share=0.0)
    assert full["markings"]["pavement_share"] == 1.0
    assert (
        none["markings"]["pavement_share"] == 0.0 and none["markings"]["pavement_width_m"] is None
    )
    assert none["markings"]["parts"] < full["markings"]["parts"]
