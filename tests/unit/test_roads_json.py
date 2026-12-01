"""roads.json: the roads of a tile as data for an engine (FRK-95)."""

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString

from fraktal import biomes
from fraktal.blender_export import export_scene, road_data
from fraktal.procedural import generate_world
from fraktal.render3d import scene_sha256


def _roads() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "id": ["b", "a", "far"],
            "road_class": ["arterial", "local", "local"],
            "width_m": [12.0, 6.0, 6.0],
            "bridge": [1.0, 0.0, 0.0],
            "geometry": [
                LineString([(1000.0, 2000.0), (1100.0, 2000.0)]),
                LineString([(1050.0, 1950.0), (1050.0, 2050.0)]),
                LineString([(5000.0, 5000.0), (5100.0, 5000.0)]),
            ],
        },
        crs="EPSG:32636",
    )


def test_golden_road_data_for_two_roads_and_one_outside_the_tile() -> None:
    data = road_data(_roads(), 1000.0, 1950.0, 100.0, "left")
    assert data == {
        "schema": 1,
        "drive_side": "left",
        "roads": [
            {
                "id": "a",
                "class": "local",
                "width_m": 6.0,
                "bridge": False,
                "centreline": [[50.0, 0.0], [50.0, 100.0]],
            },
            {
                "id": "b",
                "class": "arterial",
                "width_m": 12.0,
                "bridge": True,
                "centreline": [[0.0, 50.0], [100.0, 50.0]],
            },
        ],
    }


def test_the_export_writes_roads_json_without_touching_the_scene_hash(tmp_path: Path) -> None:
    centre = (32.55, 15.64)
    world = tmp_path / "w"
    generate_world(world, centre, 3, biomes.resolve("manila_quezon", {"size_m": 1000.0}))
    export_scene(world, tmp_path / "a", centre, 300.0, 1.0)
    first = (tmp_path / "a" / "roads.json").read_bytes()
    data = json.loads(first)
    assert data["schema"] == 1 and data["drive_side"] in ("left", "right")
    assert len(data["roads"]) >= 1
    assert {r["class"] for r in data["roads"]} <= {"arterial", "local", "track"}
    ids = [r["id"] for r in data["roads"]]
    assert ids == sorted(ids)
    export_scene(world, tmp_path / "b", centre, 300.0, 1.0)
    assert (tmp_path / "b" / "roads.json").read_bytes() == first
    before = scene_sha256(tmp_path / "a")
    (tmp_path / "a" / "roads.json").unlink()
    assert scene_sha256(tmp_path / "a") == before  # Blender's inputs, and so its output, unchanged
