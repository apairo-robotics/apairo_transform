"""The dtype rule of the package, in one place.

Every step that computes positions or values computes in float64, and returns:

- the float dtype it was given (float32 in, float32 out);
- float64 when it was given integers or booleans, which cannot hold the result.

The output dtype depends on the input dtype alone, never on the values. A step
that only selects or mirrors points returns the dtype it was given.

float32 has a step of 0.5 m at a UTM northing, so a float32 cloud loses its
centimetres in map coordinates. The steps that apply a pose warn when that
happens; cast the cloud first to keep them::

    ds = ds.transform("lidar", CastTo(np.float64))
"""

from __future__ import annotations

import warnings

import numpy as np

# Past this distance (metres), two neighbouring float32 are over 1 mm apart.
_FAR = 2.0**14


def float_dtype(*arrays: np.ndarray) -> np.dtype:
    """The dtype of a result computed from *arrays*."""
    dtype = np.result_type(*arrays)
    return np.dtype(np.float64) if dtype.kind in "biu" else dtype


def warn_if_coarse(dtype: np.dtype, translation: np.ndarray, step: str) -> None:
    """Warn when *translation* moves a cloud where *dtype* loses millimetres."""
    if dtype.itemsize < 8 and np.abs(translation).max() >= _FAR:
        warnings.warn(
            f"{step} moves a {dtype} cloud {np.abs(translation).max():.0f} m away, "
            f"where {dtype} rounds positions by more than a millimetre (0.5 m at "
            f"a UTM northing). Cast the cloud first, CastTo(np.float64), or use "
            f"poses relative to a local origin.",
            stacklevel=3,
        )
