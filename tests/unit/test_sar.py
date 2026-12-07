import json
from pathlib import Path

import numpy as np
import pytest
import rasterio

from fraktal import biomes, render, sar
from fraktal.procedural import generate_world

CENTER = (101.7, 3.1)


def test_class_levels_map_codes_and_roofs_override() -> None:
    surface = np.array([[10, 80], [202, 50]], dtype="uint8")
    mask = np.array([[0, 0], [0, 1]], dtype="uint8")
    sigma, exponent = sar.class_levels(surface, mask)
    assert sigma[0, 0] == pytest.approx(0.20)
    assert sigma[0, 1] < sigma[1, 0] < sigma[0, 0]  # water < asphalt < trees
    assert (sigma[1, 1], exponent[1, 1]) == sar.ROOF
    assert exponent[0, 1] == 12.0


def test_sar_tile_shares_the_optical_grid(tmp_path: Path) -> None:
    world = tmp_path / "world"
    cfg = biomes.resolve("dense_urban")
    generate_world(world, CENTER, 3, cfg)
    config = sar.SarConfig(gsd_m=5.0, size_m=600.0)
    tif = sar.render_sar(world, CENTER, tmp_path / "out", config)
    grid = render.RenderConfig(gsd_m=5.0, size_m=600.0, tile_px=120)
    epsg, transform, (_, side) = render.region_grid(CENTER, grid)
    with rasterio.open(tif) as src:
        assert src.crs.to_epsg() == epsg
        assert src.transform == transform
        assert (src.width, src.height, src.count) == (side, side, 1)
        data = src.read(1)
        assert src.tags()["band"] == "C"
    assert data.dtype == np.float32
    assert np.isfinite(data).all() and (data >= 0).all()
    with rasterio.open(tif.parent / "sar_labels.tif") as src:
        labels = src.read(1)
        assert src.transform == transform
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert (labels > 0).any()
    assert data[labels == 2].mean() < 0.5 * data[labels == 0].mean()
    again = sar.render_sar(world, CENTER, tmp_path / "out2", config)
    with rasterio.open(again) as src:
        assert np.array_equal(src.read(1), data)


def test_chain_outputs_and_pairing_with_an_optical_tile(tmp_path: Path) -> None:
    world = tmp_path / "world"
    generate_world(world, CENTER, 3, biomes.resolve("dense_urban"))
    config = sar.SarConfig(gsd_m=10.0, size_m=600.0, seed=4)
    grid = render.RenderConfig(gsd_m=10.0, size_m=600.0, tile_px=60)
    epsg, transform, (_, side) = render.region_grid(CENTER, grid)
    optical = tmp_path / "optical"
    optical.mkdir()
    with rasterio.open(
        optical / "tile.tif", "w", driver="GTiff", width=side, height=side, count=1,
        dtype="uint8", crs=f"EPSG:{epsg}", transform=transform,
    ) as dst:  # fmt: skip
        dst.write(np.zeros((side, side), dtype="uint8"), 1)
    tif = sar.render_sar(world, CENTER, tmp_path / "a", config, optical)
    again = sar.render_sar(world, CENTER, tmp_path / "b", config)
    with (
        rasterio.open(tif.parent / "sar_u8.tif") as a,
        rasterio.open(again.parent / "sar_u8.tif") as b,
    ):
        assert a.dtypes == ("uint8",) and a.transform == transform
        assert np.array_equal(a.read(1), b.read(1))
    pair = json.loads((tif.parent / "pair.json").read_text())
    assert pair["world_id"] and pair["seed"] == 4
    other = sar.SarConfig(gsd_m=20.0, size_m=600.0)
    with pytest.raises(ValueError, match="not on the SAR grid"):
        sar.render_sar(world, CENTER, tmp_path / "c", other, optical)
