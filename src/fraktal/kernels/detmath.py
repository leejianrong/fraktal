"""``hypot`` and ``atan2`` from ``+ - * /`` and ``sqrt`` alone, so every machine gets the same bits.

The C library's ``hypot`` and ``atan2`` are allowed to differ in the last bit between versions:
glibc 2.39 and 2.43 do, and that alone moved a simulation's hash (FRK-209, ADR-0003). IEEE 754
rounds those five operations exactly, so a result built only from them is the same everywhere.
Arrays in, arrays out (scalars work too). Accuracy is within a couple of ulps of the C library.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_PI = 3.141592653589793
_PI_2 = 1.5707963267948966
_PI_4 = 0.7853981633974483
_MOREBITS = 6.123233995736765886130e-17  # pi/2 = _PI_2 + _MOREBITS, to keep the last bits
_TAN_PI_8 = 0.66  # Cephes: reduce with (x-1)/(x+1) above this
_P = (-8.750608600031904122785e-1, -1.615753718733365076637e1, -7.500855792314704667340e1,
      -1.228866684490136173410e2, -6.485021904942025371773e1)  # fmt: skip
_Q = (2.485846490142306297962e1, 1.650270098316988542046e2, 4.328810604912902668951e2,
      4.853903996359136964868e2, 1.945506571482613964425e2)  # fmt: skip


def hypot(x: Any, y: Any) -> Any:
    """``sqrt(x*x + y*y)``: correctly rounded square root of a correctly rounded sum."""
    x, y = np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64")
    out = np.sqrt(x * x + y * y)
    return out[()] if out.ndim == 0 else out


def _atan_unit(r: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Arctangent of ``r`` in [0, 1] (Cephes ``atan``: reduce, then a rational polynomial)."""
    high = r > _TAN_PI_8
    x = np.where(high, (r - 1.0) / (r + 1.0), r)
    z = x * x
    num: Any = _P[0]
    for c in _P[1:]:
        num = num * z + c
    den: Any = z + _Q[0]
    for c in _Q[1:]:
        den = den * z + c
    out = x + x * (z * num / den)
    result: np.ndarray[Any, Any] = np.where(high, _PI_4 + (out + 0.25 * _MOREBITS), out)
    return result


def atan2(y: Any, x: Any) -> Any:
    """Angle of the vector ``(x, y)`` in (-pi, pi], like ``numpy.arctan2``."""
    y, x = np.asarray(y, dtype="float64"), np.asarray(x, dtype="float64")
    ay, ax = np.abs(y), np.abs(x)
    swap = ay > ax
    hi, lo = np.where(swap, ay, ax), np.where(swap, ax, ay)
    ratio = np.divide(lo, hi, out=np.zeros(np.broadcast(x, y).shape), where=hi > 0.0)
    angle = _atan_unit(ratio)
    angle = np.where(swap, (_PI_2 - angle) + _MOREBITS, angle)
    angle = np.where(np.signbit(x), (_PI - angle) + 2.0 * _MOREBITS, angle)
    out = np.copysign(angle, y)
    return out[()] if out.ndim == 0 else out
