"""Counter-based randomness for the stepped simulation (ADR-0017).

A draw is a pure hash of ``(key, agent, tick, purpose)``: no generator state to carry, so it does
not depend on how many agents exist, on their order, or on whether a run was stopped and resumed.
The key comes from ``fraktal.ids.substream`` (``run_key`` in ``fraktal.sim``). The hash is
splitmix64.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

_G = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31, _S11 = np.uint64(30), np.uint64(27), np.uint64(31), np.uint64(11)
_UNIT = 1.0 / 9007199254740992.0  # 2**-53

# what a draw is for: the same car and tick must not give one answer to two questions
PURPOSE_PATIENCE = 1  # how long a car waits at a crossing before it stops giving way
PURPOSE_ROUTE = 2  # which way a person goes at a junction
PURPOSE_STOP = 3  # whether a person stops to look or chat this tick
PURPOSE_STOP_LEN = 4  # how long that stop lasts
PURPOSE_GROUP = 5  # whether a person leads a group
PURPOSE_GROUP_SIZE = 6  # how many people it has


@njit(cache=True)
def _mix(z: Any) -> Any:
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def hash_u64(key: Any, agent: Any, tick: Any, purpose: Any) -> Any:
    h = _mix(np.uint64(key) + _G)
    h = _mix(h ^ _mix(np.uint64(agent) + _G))
    h = _mix(h ^ _mix(np.uint64(tick) + _G))
    return _mix(h ^ _mix(np.uint64(purpose) + _G))


@njit(cache=True)
def _uniform_many(
    key: Any, agents: np.ndarray[Any, Any], tick: Any, purpose: Any
) -> np.ndarray[Any, Any]:
    out = np.empty(len(agents))
    for i in range(len(agents)):
        out[i] = float(hash_u64(key, agents[i], tick, purpose) >> _S11) * _UNIT
    return out


def uniform(key: int, agents: Any, tick: int, purpose: int) -> np.ndarray[Any, Any]:
    """Draws in [0, 1), one per agent index in ``agents``, for one tick and one purpose."""
    ids = np.atleast_1d(np.asarray(agents)).astype("uint64")
    return _uniform_many(np.uint64(key), ids, np.uint64(tick), np.uint64(purpose))


@njit(cache=True)
def unit(key: Any, agent: Any, tick: Any, purpose: Any) -> Any:
    """One draw in [0, 1), for use inside other numba kernels."""
    return float(hash_u64(key, agent, tick, purpose) >> _S11) * _UNIT


__all__ = [
    "PURPOSE_GROUP",
    "PURPOSE_GROUP_SIZE",
    "PURPOSE_PATIENCE",
    "PURPOSE_ROUTE",
    "PURPOSE_STOP",
    "PURPOSE_STOP_LEN",
    "hash_u64",
    "uniform",
    "unit",
]
