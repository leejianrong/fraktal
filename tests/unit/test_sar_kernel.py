import math

import numpy as np
import pytest

from fraktal.kernels.sar import backscatter, local_incidence_cos

SIGMA = 0.1


def flat(shape: tuple[int, int] = (5, 5)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros(shape), np.full(shape, SIGMA), np.full(shape, 1.5)


def test_golden_flat_ground_returns_its_reference_level() -> None:
    dsm, sigma, n = flat()
    out = backscatter(dsm, 5.0, 90.0, 35.0, sigma, n)
    assert out.dtype == np.float32
    assert out.shape == dsm.shape
    assert np.allclose(out, SIGMA)


def test_golden_ramp_facing_the_radar_is_brighter_and_facing_away_is_darker() -> None:
    # Radar looks east. A ramp rising 1:1 towards the east faces it; 45 deg slope at 35 deg
    # incidence gives a local angle of 10 deg, a ramp falling to the east one of 80 deg.
    dsm, sigma, n = flat((3, 5))
    dsm[:] = np.arange(5, dtype=float)  # rises 1 m per 1 m pixel towards the east
    inner = (1, slice(1, 4))
    facing = local_incidence_cos(dsm, 1.0, 90.0, 35.0)[inner]
    away = local_incidence_cos(dsm[:, ::-1].copy(), 1.0, 90.0, 35.0)[inner]
    expected_facing = (math.cos(math.radians(35)) + math.sin(math.radians(35))) / math.sqrt(2)
    assert np.allclose(facing, expected_facing)
    c35, s35 = math.cos(math.radians(35)), math.sin(math.radians(35))
    assert np.allclose(away, (c35 - s35) / math.sqrt(2))
    bright = backscatter(dsm, 1.0, 90.0, 35.0, sigma, n)[inner]
    dark = backscatter(dsm[:, ::-1].copy(), 1.0, 90.0, 35.0, sigma, n)[inner]
    assert (bright > SIGMA).all() and (dark < SIGMA).all()


def test_look_azimuth_is_a_compass_bearing() -> None:
    dsm = np.zeros((5, 5))
    dsm[:] = np.arange(5, dtype=float)[:, None]  # rows run north to south: rises towards the south
    south = local_incidence_cos(dsm, 1.0, 180.0, 35.0)[2, 2]
    north = local_incidence_cos(dsm, 1.0, 0.0, 35.0)[2, 2]
    assert south > north


def test_higher_exponent_darkens_oblique_pixels_more() -> None:
    dsm, sigma, _ = flat()
    dsm[:] = np.arange(5, dtype=float)[::-1]  # faces away from an eastward radar
    low = backscatter(dsm, 1.0, 90.0, 35.0, sigma, np.full(dsm.shape, 1.0))
    high = backscatter(dsm, 1.0, 90.0, 35.0, sigma, np.full(dsm.shape, 12.0))
    assert (high < low).all()


@pytest.mark.parametrize("bad", [0.0, 90.0, -5.0])
def test_incidence_outside_the_open_range_is_rejected(bad: float) -> None:
    dsm, sigma, n = flat()
    with pytest.raises(ValueError, match="incidence"):
        backscatter(dsm, 5.0, 90.0, bad, sigma, n)


def test_shape_mismatch_is_rejected() -> None:
    dsm, sigma, n = flat()
    with pytest.raises(ValueError, match="shape"):
        backscatter(dsm, 5.0, 90.0, 35.0, sigma[:2], n)
