import math

import numpy as np
import pytest

from fraktal.kernels.sar import backscatter, local_incidence_cos, project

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


def block_scene() -> np.ndarray:
    dsm = np.zeros((5, 16))
    dsm[:, 8:11] = 10.0  # a 10 m block on 5 m pixels
    return dsm


def test_golden_block_layover_double_bounce_and_shadow() -> None:
    # Radar looks east at 45 degrees: the roof moves 2 px west onto the ground in front of the
    # wall (layover), the wall foot gets a bright corner line, 2 px behind the block get nothing.
    dsm = block_scene()
    image, labels = project(dsm, 5.0, 90.0, 45.0, np.full(dsm.shape, 0.1))
    assert "".join(map(str, labels[2])) == "0000001100022000"
    assert image[2, 7] > 0.8  # layover plus double bounce
    assert image[2, 6] == pytest.approx(0.2, abs=0.02)  # roof over ground
    assert np.allclose(image[2, [1, 2, 3, 4]], 0.1)  # open ground is untouched


def test_projection_conserves_power_away_from_the_scene_edges() -> None:
    dsm = block_scene()
    sigma = np.full(dsm.shape, 0.1)
    image, _ = project(dsm, 5.0, 90.0, 45.0, sigma, corner_gain=0.0)
    lit_total = float(image[2].sum())
    assert lit_total <= float(sigma[2].sum()) + 1e-6  # shadow only removes power


def test_flat_ground_is_unchanged_in_any_direction() -> None:
    dsm = np.zeros((12, 12))
    for az in (0.0, 37.0, 90.0, 215.0):
        image, labels = project(dsm, 5.0, az, 35.0, np.full(dsm.shape, 0.1))
        assert np.allclose(image[3:9, 3:9], 0.1, atol=0.02)
        assert not labels[3:9, 3:9].any()


def test_a_uniform_lift_of_the_surface_changes_nothing() -> None:
    dsm = block_scene()
    sigma = np.full(dsm.shape, 0.1)
    low = project(dsm, 5.0, 90.0, 45.0, sigma)
    high = project(dsm + 300.0, 5.0, 90.0, 45.0, sigma)
    assert np.array_equal(low[0], high[0]) and np.array_equal(low[1], high[1])
