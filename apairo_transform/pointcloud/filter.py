"""Point-cloud transforms — applied at access time to (N, D) float arrays.

Typical usage::

    ds = ds.transform("lidar", RangeFilter(max=50.0))
    ds = ds.transform("lidar", Compose([RangeFilter(max=50.0), RandomSubsample(4096)]))
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from apairo_transform._dtype import float_dtype, warn_if_coarse
from apairo_transform._random import Rng


def _l2_norm(pc: np.ndarray) -> np.ndarray:
    """Default norm: L2 / Euclidean distance on the XYZ columns.

    A module-level function (not a ``functools.partial``) so a saved chain
    can name it."""
    return np.linalg.norm(pc, axis=1)


class RangeFilter:
    """Keep only points whose distance from the origin is within ``[min, max)``:
    a point exactly at ``max`` is dropped.

    The distance metric is controlled by ``norm``, a callable
    ``(ndarray of shape (N, 3)) -> (N,)`` that returns one distance per point.
    Defaults to the L2 / Euclidean norm.

    Common examples::

        RangeFilter(max=50.0)                                          # L2
        RangeFilter(max=50.0, norm=lambda pc: np.max(np.abs(pc), axis=1))   # L-inf
        RangeFilter(max=50.0, norm=lambda pc: np.sum(np.abs(pc), axis=1))   # L1

    Args:
        min:  Minimum range (metres), inclusive.  ``None`` (default) disables
              the lower bound.
        max:  Maximum range (metres), exclusive.  ``None`` (default) disables
              the upper bound.
        norm: Callable ``(N, 3) -> (N,)`` computing per-point distances.
    """

    def __init__(
        self,
        min: Optional[float] = None,
        max: Optional[float] = None,
        norm: Callable[[np.ndarray], np.ndarray] = _l2_norm,
    ) -> None:
        if min is not None and min < 0:
            raise ValueError(f"min must be >= 0, got {min}")
        if max is not None and max <= 0:
            raise ValueError(f"max must be > 0, got {max}")
        if min is not None and max is not None and min >= max:
            raise ValueError(f"min ({min}) must be < max ({max})")
        self._min = min
        self._max = max
        self._norm = norm

    def compute_mask(self, pc: np.ndarray) -> np.ndarray:
        """Return the boolean keep-mask without applying it.

        Useful when multiple aligned arrays (e.g. point cloud + labels) must
        be filtered with the same mask::

            mask   = RangeFilter(max=50.0).compute_mask(pc)
            pc     = pc[mask]
            labels = labels[mask]
        """
        pc = np.asarray(pc)
        ranges = self._norm(pc[:, :3])
        mask = np.ones(len(pc), dtype=bool)
        if self._min is not None:
            mask &= ranges >= self._min
        if self._max is not None:
            mask &= ranges < self._max
        return mask

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        return np.asarray(pc)[self.compute_mask(pc)]

    def __repr__(self) -> str:
        return f"RangeFilter(min={self._min}, max={self._max}, norm={self._norm!r})"


class RandomSubsample:
    """Randomly subsample a point cloud to at most ``n`` points.

    If the cloud already has fewer than ``n`` points it is returned unchanged.

    Args:
        n:    Target number of points.
        seed: Optional RNG seed for reproducibility.
    """

    def __init__(self, n: int, seed: Optional[int] = None) -> None:
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}")
        self._n = n
        self._rng = Rng(seed)

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        if len(pc) <= self._n:
            return pc
        idx = self._rng.choice(len(pc), self._n, replace=False)
        return pc[idx]

    def __repr__(self) -> str:
        return f"RandomSubsample(n={self._n})"


class ShufflePoints:
    """Randomly permute the order of points.

    Useful to break spatial ordering biases before feeding into models that
    process points sequentially.

    Args:
        seed: Optional RNG seed for reproducibility.
    """

    # Training only: removed by ds.inference() (apairo).
    inference = False

    def __init__(self, seed: Optional[int] = None) -> None:
        self._rng = Rng(seed)

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        perm = self._rng.permutation(len(pc))
        return pc[perm]

    def __repr__(self) -> str:
        return "ShufflePoints()"


class HeightFilter:
    """Keep only points whose Z coordinate is within ``[min, max)``: a point
    exactly at ``max`` is dropped.

    Useful as a coarse ground-removal or sky-clipping step before registration
    or visualisation.

    Args:
        min: Minimum Z value (metres).  ``None`` disables the lower bound.
        max: Maximum Z value (metres).  ``None`` disables the upper bound.
    """

    def __init__(self, min: Optional[float] = None, max: Optional[float] = None) -> None:
        self._min = min
        self._max = max

    def compute_mask(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        mask = np.ones(len(pc), dtype=bool)
        if self._min is not None:
            mask &= pc[:, 2] >= self._min
        if self._max is not None:
            mask &= pc[:, 2] < self._max
        return mask

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        return np.asarray(pc)[self.compute_mask(pc)]

    def __repr__(self) -> str:
        return f"HeightFilter(min={self._min}, max={self._max})"


class BoxFilter:
    """Keep only points inside an axis-aligned XY (and optionally Z) box.

    A region-of-interest crop in the cloud's own frame: useful to restrict a
    scan to the robot's footprint or a fixed working volume before downstream
    processing.

    Args:
        x_min, x_max: X range (metres). ``None`` disables that bound.
        y_min, y_max: Y range (metres). ``None`` disables that bound.
        z_min, z_max: Optional Z range (metres).
    """

    def __init__(
        self,
        x_min: Optional[float] = None,
        x_max: Optional[float] = None,
        y_min: Optional[float] = None,
        y_max: Optional[float] = None,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
    ) -> None:
        self._x = (x_min, x_max)
        self._y = (y_min, y_max)
        self._z = (z_min, z_max)

    def compute_mask(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        mask = np.ones(len(pc), dtype=bool)
        for axis, (lo, hi) in enumerate((self._x, self._y, self._z)):
            if lo is not None:
                mask &= pc[:, axis] >= lo
            if hi is not None:
                mask &= pc[:, axis] <= hi
        return mask

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        return np.asarray(pc)[self.compute_mask(pc)]

    def __repr__(self) -> str:
        return f"BoxFilter(x={self._x}, y={self._y}, z={self._z})"


class TransformPoints:
    """Apply a fixed 4×4 rigid-body transform to the XYZ columns of a point cloud.

    Useful for static calibration transforms (e.g. lidar-to-camera extrinsic).
    For per-frame dynamic poses use a ``sample_transform`` that reads the pose
    key from the sample directly.

    Computed in float64 and returned in the cloud's float dtype (float64 for an
    integer cloud). To move a float32 cloud to map coordinates (UTM), cast it
    first with ``CastTo(np.float64)``: float32 has a step of 0.5 m there, and a
    warning says so.

    Args:
        T: A ``(4, 4)`` homogeneous transformation matrix (float64).
    """

    def __init__(self, T: np.ndarray) -> None:
        T = np.array(T, dtype=np.float64)  # a copy: later edits by the caller do not reach it
        if T.shape != (4, 4):
            raise ValueError(f"T must be (4, 4), got {T.shape}")
        self._R = T[:3, :3].copy()
        self._t = T[:3, 3].copy()

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        dtype = float_dtype(pc)
        warn_if_coarse(dtype, self._t, "TransformPoints")
        pc = pc.astype(np.float64)  # a copy
        pc[:, :3] = pc[:, :3] @ self._R.T + self._t
        return pc.astype(dtype, copy=False)

    def __repr__(self) -> str:
        return "TransformPoints()"


class ChannelSelect:
    """Select a subset of components along the last axis.

    Works on a 2-D point cloud ``(N, C)`` -- keeping columns, the common case --
    and on a 1-D per-frame vector ``(C,)`` such as a pose/state row, where it
    keeps the chosen components.

    Args:
        channels: Indices to keep along the last axis (e.g. ``[0, 1, 2]`` for
            xyz of a cloud, or ``range(7)`` for the pose of an Odometry row).
    """

    def __init__(self, channels: list[int]) -> None:
        if not channels:
            raise ValueError("channels must not be empty")
        self._channels = list(channels)

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        return pc[..., self._channels]

    def __repr__(self) -> str:
        return f"ChannelSelect(channels={self._channels})"
