"""A SAR backscatter tile from a world, on the optical grid (FRK-179, ADR-0015).

Reads the world's DEM, land cover, roads and buildings, builds a DSM, maps classes to a
reference backscatter level and an exponent, and calls ``kernels.sar.backscatter``. The output is
a single-band float32 GeoTIFF of linear sigma0 whose grid equals the optical render's grid for
the same centre, size and pixel size, so the two pair by position.

The values are plausible textbook levels, not fits to real SAR chips.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling

from fraktal import render, world
from fraktal.kernels.sar import backscatter, project

# (sigma_ref linear at the nominal angle, exponent). Rough surfaces fall off slowly; smooth and
# specular ones (asphalt, water) fall off fast. dB at 35 degrees in brackets.
LEVELS: dict[int, tuple[float, float]] = {
    10: (0.20, 1.0),  # tree cover (-7)
    20: (0.12, 1.0),  # shrubland (-9)
    30: (0.08, 1.2),  # grassland (-11)
    40: (0.12, 1.2),  # cropland (-9)
    50: (0.20, 1.5),  # built-up ground (-7)
    60: (0.06, 2.0),  # bare soil (-12)
    80: (0.006, 12.0),  # water, specular (-22)
    90: (0.15, 1.0),  # herbaceous wetland (-8)
    95: (0.25, 1.0),  # mangroves (-6)
    render.ROAD_LOCAL: (0.06, 2.0),  # dirt street (-12)
    render.ROAD_ARTERIAL: (0.02, 4.0),  # asphalt (-17)
}
ROOF = (0.25, 1.0)  # roofs and walls seen from above (-6)
DEFAULT = (0.08, 1.5)


@dataclass(frozen=True)
class SarConfig:
    gsd_m: float = 5.0
    size_m: float = 2000.0
    look_azimuth_deg: float = 90.0  # compass bearing the radar looks towards
    incidence_deg: float = 35.0
    band: str = "C"
    polarisation: str = "VV"
    corner_gain: float = 1.0  # double bounce at wall feet, linear power (0 turns it off)


def class_levels(surface: Any, building_mask: Any) -> tuple[Any, Any]:
    """Per-pixel ``(sigma_ref, exponent)`` float32 arrays from surface codes and footprints."""
    sigma = np.full(surface.shape, DEFAULT[0], dtype=np.float32)
    exponent = np.full(surface.shape, DEFAULT[1], dtype=np.float32)
    for code, (level, power) in LEVELS.items():
        hit = surface == code
        sigma[hit], exponent[hit] = level, power
    sigma[building_mask > 0], exponent[building_mask > 0] = ROOF
    return sigma, exponent


def render_sar(
    world_dir: Path,
    center_lonlat: tuple[float, float],
    out_dir: Path,
    config: SarConfig | None = None,
) -> Path:
    """Write ``sar.tif``, ``sar_labels.tif`` and ``sar.json``; returns the ``sar.tif`` path."""
    config = config or SarConfig()
    grid = render.RenderConfig(
        gsd_m=config.gsd_m,
        size_m=config.size_m,
        tile_px=render.tile_px_for(config.size_m, config.gsd_m),
    )
    epsg, transform, (_, side) = render.region_grid(center_lonlat, grid)
    dem = render._warp(world_dir / "dem.tif", transform, epsg, side, Resampling.bilinear)
    landcover = render._warp(world_dir / "landcover.tif", transform, epsg, side, Resampling.nearest)
    buildings = world.read_layer(world_dir / "buildings.parquet", "building").to_crs(epsg)
    height, mask, _ = render._building_rasters(buildings, transform, side)
    surface = landcover
    roads_path = world_dir / "roads.parquet"
    if roads_path.is_file():
        road = render._road_raster(
            world.read_layer(roads_path, "road").to_crs(epsg), transform, side
        )
        road[mask > 0] = 0
        surface = np.where(road > 0, road, landcover).astype("uint8")
    sigma_ref, exponent = class_levels(surface, mask)
    sigma0 = backscatter(
        dem + height,
        config.gsd_m,
        config.look_azimuth_deg,
        config.incidence_deg,
        sigma_ref,
        exponent,
    )
    surface_height = dem + height
    sigma0, labels = project(
        surface_height,
        config.gsd_m,
        config.look_azimuth_deg,
        config.incidence_deg,
        sigma0,
        config.corner_gain,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tif = out_dir / "sar.tif"
    meta = {
        "band": config.band,
        "polarisation": config.polarisation,
        "look_azimuth_deg": config.look_azimuth_deg,
        "incidence_deg": config.incidence_deg,
        "gsd_m": config.gsd_m,
        "units": "linear sigma0 (power)",
        "labels": "sar_labels.tif: 1 layover, 2 shadow (no return)",
        "crs": f"EPSG:{epsg}",
    }
    with rasterio.open(
        out_dir / "sar_labels.tif", "w", driver="GTiff", width=side, height=side, count=1,
        dtype="uint8", crs=f"EPSG:{epsg}", transform=transform, compress="deflate",
    ) as dst:  # fmt: skip
        dst.write(labels, 1)
    with rasterio.open(
        tif, "w", driver="GTiff", width=side, height=side, count=1, dtype="float32",
        crs=f"EPSG:{epsg}", transform=transform, compress="deflate",
    ) as dst:  # fmt: skip
        dst.write(sigma0, 1)
        dst.update_tags(**{k: str(v) for k, v in meta.items()})
    (out_dir / "sar.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return tif
