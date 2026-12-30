import hashlib

import numpy as np

from fraktal.kernels.detmath import atan2, hypot


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    x = np.concatenate([rng.normal(0, 100, 50_000), rng.normal(0, 1e-3, 5_000), [0.0, -0.0, 1.0]])
    y = np.concatenate([rng.normal(0, 100, 50_000), rng.normal(0, 1e-3, 5_000), [0.0, 0.0, -0.0]])
    return x, y


def test_hypot_and_atan2_agree_with_the_c_library_to_a_few_ulps() -> None:
    x, y = _inputs()
    assert np.allclose(hypot(x, y), np.hypot(x, y), rtol=4e-16, atol=0.0)
    err = np.abs(atan2(y, x) - np.arctan2(y, x))
    assert err.max() < 1e-15


def test_the_axes_and_signed_zeros_come_out_as_in_numpy() -> None:
    pts = [(0.0, 1.0), (1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 0.0), (-0.0, 0.0), (0.0, -0.0),
           (-0.0, -0.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)]  # fmt: skip
    for y, x in pts:
        assert atan2(y, x) == np.arctan2(y, x) or abs(atan2(y, x) - np.arctan2(y, x)) < 1e-15
    assert np.signbit(atan2(-0.0, 1.0)) and atan2(0.0, -0.0) == np.pi


def test_scalars_come_back_as_scalars() -> None:
    assert hypot(3.0, 4.0) == 5.0
    assert isinstance(atan2(1.0, 1.0), float)


def test_golden_the_bits_are_fixed_so_every_machine_agrees() -> None:
    x, y = _inputs()
    digest = hashlib.sha256(atan2(y, x).tobytes() + hypot(x, y).tobytes()).hexdigest()
    assert digest == "6ac56ad90764e98b0495a9612f3e8ff337411a1e2c6bc98b93fc85adb984a2af"
