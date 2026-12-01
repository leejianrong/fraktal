"""Car parks with marked bays and parked cars (FRK-189, second slice)."""

from pathlib import Path

import numpy as np
from affine import Affine
from shapely import affinity
from shapely.geometry import box

from fraktal import biomes
from fraktal.blender_export import _car_park_cars
from fraktal.carparks import (
    AISLE_M,
    BAY_LENGTH_M,
    BAY_WIDTH_M,
    layout,
    parked_cars,
)
from fraktal.objects import CAR_COLOURS
from fraktal.procedural import generate_world, read_buildings, read_fields, read_roads
from fraktal.render import BAY_LINE, CAR_PARK_GROUND, _field_raster

CENTER = (-1.5, 52.0)


def _world(tmp_path: Path, seed: int = 5, biome: str = "planned_patchwork") -> Path:
    out = tmp_path / f"{biome}{seed}"
    generate_world(out, CENTER, seed, biomes.resolve(biome))
    return out


def _lots(world: Path):  # type: ignore[no-untyped-def]
    fields = read_fields(world)
    assert fields is not None
    return fields[fields.field_type == "car_park"]


def test_layout_is_two_bay_rows_either_side_of_an_aisle() -> None:
    lot = box(0.0, 0.0, 40.0, 2 + 2 * BAY_LENGTH_M + AISLE_M + 1)
    plan = layout(lot, 0.0)
    columns = int((40.0 - 2.0) // BAY_WIDTH_M)
    assert len(plan.bays) == 2 * columns
    assert len(plan.lines) == 2 * (columns + 1)
    assert all(lot.contains(line) for line in plan.lines)
    ys = sorted({round(y, 3) for _, y, _ in plan.bays})
    assert ys[1] - ys[0] == BAY_LENGTH_M + AISLE_M  # row centres are a bay and an aisle apart


def test_layout_turns_with_the_lot() -> None:
    flat = box(-30.0, -20.0, 30.0, 20.0)
    turned = affinity.rotate(flat, 30.0, origin=flat.centroid)
    assert len(layout(turned, 30.0).bays) == len(layout(flat, 0.0).bays)
    assert all(turned.buffer(0.01).contains(line) for line in layout(turned, 30.0).lines)


def test_cars_fill_a_share_of_distinct_bays_and_are_deterministic() -> None:
    lot = box(0.0, 0.0, 60.0, 40.0)
    cars = parked_cars(lot, 0.0, 7, "lot-a", len(CAR_COLOURS))
    again = parked_cars(lot, 0.0, 7, "lot-a", len(CAR_COLOURS))
    other = parked_cars(lot, 0.0, 7, "lot-b", len(CAR_COLOURS))
    bays = layout(lot, 0.0).bays
    assert cars == again and cars != other
    assert 0 < len(cars) < len(bays)
    assert len({(round(x, 2), round(y, 2)) for x, y, _, _ in cars}) == len(cars)
    assert all(lot.contains(box(x, y, x, y)) for x, y, _, _ in cars)
    assert all(0 <= colour < len(CAR_COLOURS) for *_, colour in cars)


def test_worlds_get_car_parks_off_roads_and_buildings(tmp_path: Path) -> None:
    world = _world(tmp_path)
    lots, roads, houses = _lots(world), read_roads(world), read_buildings(world)
    assert len(lots) >= 1
    carriage = roads.geometry.buffer(roads.width_m / 2, cap_style="flat").union_all()
    assert lots.geometry.intersection(carriage).area.sum() < 1.0 * len(lots)
    assert lots.geometry.intersection(houses.geometry.union_all()).area.sum() == 0.0


def test_car_parks_are_off_by_default_and_deterministic(tmp_path: Path) -> None:
    off = tmp_path / "off"
    generate_world(off, CENTER, 5, biomes.resolve("planned_patchwork", {"car_parks": {"count": 0}}))
    fields = read_fields(off)
    assert fields is None or not (fields.field_type == "car_park").any()
    a, b = _world(tmp_path / "a"), _world(tmp_path / "b")
    assert (a / "fields.parquet").read_bytes() == (b / "fields.parquet").read_bytes()


def test_the_ground_shows_asphalt_and_painted_bays(tmp_path: Path) -> None:
    world = _world(tmp_path)
    lots = _lots(world)
    west, south, east, north = lots.total_bounds
    gsd = 0.5
    side = int(max(east - west, north - south) / gsd) + 8
    transform = Affine(gsd, 0, west - 4, 0, -gsd, north + 4)
    raster = _field_raster(lots, transform, side, np.zeros((side, side), dtype="float32"))
    assert (raster == CAR_PARK_GROUND).sum() > (raster == BAY_LINE).sum() > 0


def test_the_export_parks_cars_on_the_bays_inside_the_tile(tmp_path: Path) -> None:
    lots = _lots(_world(tmp_path))
    west, south, east, north = lots.total_bounds
    size = max(east - west, north - south) + 20.0
    cars = _car_park_cars(lots, west - 10.0, south - 10.0, size, 3)
    assert len(cars) > 0
    assert all(0.0 <= x <= size and 0.0 <= y <= size for x, y, _, _ in cars)
    assert cars == _car_park_cars(lots, west - 10.0, south - 10.0, size, 3)
    assert cars != _car_park_cars(lots, west - 10.0, south - 10.0, size, 4)
