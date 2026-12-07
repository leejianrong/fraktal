"""SAR backscatter on a digital surface model (ADR-0015, ADR-0005).

Arrays and plain numbers in, arrays out. Rows run north to south, columns west to east.
Output is linear power sigma0, never dB.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit

from fraktal.kernels.shadow import shadow_mask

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


@njit(cache=True)
def _bilinear(a: np.ndarray[Any, Any], r: float, c: float) -> float:
    rows, cols = a.shape
    r = min(max(r, 0.0), rows - 1.0)
    c = min(max(c, 0.0), cols - 1.0)
    r0, c0 = min(int(r), rows - 2), min(int(c), cols - 2)
    fr, fc = r - r0, c - c0
    top = a[r0, c0] * (1 - fc) + a[r0, c0 + 1] * fc
    bottom = a[r0 + 1, c0] * (1 - fc) + a[r0 + 1, c0 + 1] * fc
    return float(top * (1 - fr) + bottom * fr)


@njit(cache=True)
def _splat(img: np.ndarray[Any, Any], r: float, c: float, value: float) -> None:
    rows, cols = img.shape
    r0, c0 = int(math.floor(r)), int(math.floor(c))
    fr, fc = r - r0, c - c0
    for dr in range(2):
        for dc in range(2):
            rr, cc = r0 + dr, c0 + dc
            if 0 <= rr < rows and 0 <= cc < cols:
                img[rr, cc] += value * (fr if dr else 1 - fr) * (fc if dc else 1 - fc)


@njit(cache=True)
def _project(
    dsm: np.ndarray[Any, Any],
    sigma0: np.ndarray[Any, Any],
    lit: np.ndarray[Any, Any],
    d_row: float,
    d_col: float,
    cot_per_px: float,
    corner_gain: float,
    corner_min_px: float,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    rows, cols = dsm.shape
    power = np.zeros((rows, cols))
    weight = np.zeros((rows, cols))
    reversed_weight = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            if not lit[r, c]:
                continue
            z0 = dsm[r, c]
            z1 = _bilinear(dsm, r + d_row, c + d_col)
            step = 1.0 - (z1 - z0) * cot_per_px  # range advance per pixel step along the look
            n = max(2, int(math.ceil(abs(step) * 2.0)))
            for k in range(n):
                t = (k + 0.5) / n
                z = z0 + t * (z1 - z0)
                shift = z * cot_per_px
                tr, tc = r + (t - shift) * d_row, c + (t - shift) * d_col
                _splat(power, tr, tc, sigma0[r, c] / n)
                _splat(weight, tr, tc, 1.0 / n)
                if step < 0:
                    _splat(reversed_weight, tr, tc, 1.0 / n)
            if (z1 - z0) * cot_per_px * -1.0 < -corner_min_px:  # a wall facing the radar
                foot = z0 * cot_per_px
                dz = (z1 - z0) * cot_per_px
                _splat(power, r - foot * d_row, c - foot * d_col, corner_gain * min(dz, 3.0) / 3.0)
    return power, weight, reversed_weight


def project(
    dsm: np.ndarray[Any, Any],
    pixel_size_m: float,
    look_azimuth_deg: float,
    incidence_deg: float,
    sigma0: np.ndarray[Any, Any],
    corner_gain: float = 1.0,
    corner_min_height_m: float = 2.0,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Layover, foreshortening, double bounce and shadow on the ground grid (FRK-180).

    Every surface pixel's ``sigma0`` is moved towards the radar by ``height * cot(incidence)``
    and spread over the range bins its pixel step covers, so power is conserved: foreshortened
    slopes pile up bright, layover adds the wall, roof and ground that share a range bin, and a
    pixel the radar cannot see (``shadow_mask``) returns nothing. A wall at least
    ``corner_min_height_m`` high that faces the radar adds a double-bounce line at its foot,
    ``corner_gain`` linear power for a wall of 3 m or more.

    Returns ``(image, labels)``: float32 linear power and a uint8 map, 1 where layover is
    present, 2 where nothing returns (shadow).
    """
    if sigma0.shape != dsm.shape:
        raise ValueError("sigma0 must have the shape of dsm")
    surface = np.ascontiguousarray(dsm - dsm.min(), dtype=np.float64)  # a uniform lift shifts all
    lit = shadow_mask(surface, pixel_size_m, look_azimuth_deg + 180.0, 90.0 - incidence_deg) == 0
    az = math.radians(look_azimuth_deg)
    cot_per_px = 1.0 / (math.tan(math.radians(incidence_deg)) * pixel_size_m)
    power, weight, rev = _project(
        surface,
        np.ascontiguousarray(sigma0, dtype=np.float64),
        np.ascontiguousarray(lit),
        -math.cos(az),
        math.sin(az),
        cot_per_px,
        corner_gain,
        corner_min_height_m * cot_per_px,
    )
    labels = np.zeros(dsm.shape, dtype=np.uint8)
    labels[rev > 0.25] = 1
    labels[weight < 0.25] = 2
    image: np.ndarray[Any, Any] = power.astype(np.float32)
    return image, labels
