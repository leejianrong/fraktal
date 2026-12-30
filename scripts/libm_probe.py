"""Hash what each libm-backed function returns on fixed inputs, in numba and numpy (FRK-209)."""

import hashlib
import json
import platform

import numpy as np
from numba import njit


def h(a: np.ndarray) -> str:  # type: ignore[type-arg]
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]


@njit(cache=False)
def nb_cos(x):  # type: ignore[no-untyped-def]
    o = np.empty_like(x)
    for i in range(len(x)):
        o[i] = np.cos(x[i])
    return o


@njit(cache=False)
def nb_sin(x):  # type: ignore[no-untyped-def]
    o = np.empty_like(x)
    for i in range(len(x)):
        o[i] = np.sin(x[i])
    return o


@njit(cache=False)
def nb_hypot(x, y):  # type: ignore[no-untyped-def]
    o = np.empty_like(x)
    for i in range(len(x)):
        o[i] = np.hypot(x[i], y[i])
    return o


@njit(cache=False)
def nb_atan2(x, y):  # type: ignore[no-untyped-def]
    o = np.empty_like(x)
    for i in range(len(x)):
        o[i] = np.arctan2(x[i], y[i])
    return o


@njit(cache=False)
def nb_pow(x):  # type: ignore[no-untyped-def]
    o = np.empty_like(x)
    for i in range(len(x)):
        o[i] = (x[i] / 3.7) ** 4 + (x[i] / 5.1) ** 2
    return o


def main() -> None:
    r = np.random.default_rng(1)
    x = r.uniform(-50, 50, 200_000)
    y = r.uniform(-50, 50, 200_000)
    out = {
        "glibc": " ".join(platform.libc_ver()),
        "numba_cos": h(nb_cos(x)), "np_cos": h(np.cos(x)),
        "numba_sin": h(nb_sin(x)), "np_sin": h(np.sin(x)),
        "numba_hypot": h(nb_hypot(x, y)), "np_hypot": h(np.hypot(x, y)),
        "numba_atan2": h(nb_atan2(x, y)), "np_atan2": h(np.arctan2(x, y)),
        "numba_pow": h(nb_pow(x)),
    }  # fmt: skip
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
