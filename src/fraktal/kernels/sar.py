"""SAR backscatter on a digital surface model (ADR-0015, ADR-0005).

Arrays and plain numbers in, arrays out. Rows run north to south, columns west to east.
Output is linear power sigma0, never dB.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MIN_COS = 1e-3  # surfaces turned away from the radar keep a floor, so the power stays finite


def local_incidence_cos(
    dsm: np.ndarray[Any, Any],
    pixel_size_m: float,
    look_azimuth_deg: float,
    incidence_deg: float,
) -> np.ndarray[Any, Any]:
    """Cosine of the local incidence angle between the radar ray and the surface normal.

    ``look_azimuth_deg`` is the compass bearing the radar looks towards, clockwise from north.
    ``incidence_deg`` is the angle from the vertical for a flat surface. A slope that rises away
    from the radar faces it and gets a smaller local angle. Values are clipped to ``MIN_COS``;
    pixels at or below it face away (radar shadow is decided in FRK-180, not here).
    """
    if dsm.ndim != 2:
        raise ValueError("dsm must be 2D")
    if pixel_size_m <= 0:
        raise ValueError("pixel_size_m must be positive")
    if not 0 < incidence_deg < 90:
        raise ValueError("incidence_deg must be strictly between 0 and 90")
    surface = np.asarray(dsm, dtype=np.float64)
    d_row, d_col = np.gradient(surface, pixel_size_m)
    east, north = d_col, -d_row
    az, inc = math.radians(look_azimuth_deg), math.radians(incidence_deg)
    toward = math.sin(az) * east + math.cos(az) * north  # rise per metre along the look direction
    cos_local = (math.cos(inc) + math.sin(inc) * toward) / np.sqrt(1.0 + east**2 + north**2)
    result: np.ndarray[Any, Any] = np.clip(cos_local, MIN_COS, 1.0)
    return result


def backscatter(
    dsm: np.ndarray[Any, Any],
    pixel_size_m: float,
    look_azimuth_deg: float,
    incidence_deg: float,
    sigma_ref: np.ndarray[Any, Any],
    exponent: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Linear sigma0 (float32, same shape as ``dsm``).

    ``sigma_ref`` is what flat ground of each pixel's class returns at ``incidence_deg``;
    ``exponent`` says how fast it falls with ``cos(theta_local)``: about 1 for rough vegetation,
    larger for smooth and specular surfaces such as water.
    """
    if sigma_ref.shape != dsm.shape or exponent.shape != dsm.shape:
        raise ValueError("sigma_ref and exponent must have the shape of dsm")
    cos_local = local_incidence_cos(dsm, pixel_size_m, look_azimuth_deg, incidence_deg)
    ratio = cos_local / math.cos(math.radians(incidence_deg))
    result: np.ndarray[Any, Any] = (sigma_ref * ratio**exponent).astype(np.float32)
    return result
