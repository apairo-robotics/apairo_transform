"""In-memory voxel-grid transforms — applied at access time to (N, D) arrays.

Unlike :mod:`apairo_preprocess`'s ``VoxelisePointCloud`` (which writes to disk),
these transforms run entirely in memory and are designed for use with
``dataset.transform()``.

Typical usage::

    from apairo_transform.pointcloud import VoxelDownsample, VoxelToCoords

    ds = ds.transform("lidar",    VoxelDownsample(voxel_size=0.1, max_range=50.0))
    ds = ds.transform("voxelised", VoxelToCoords(voxel_size=0.1), output="coords")
"""

from __future__ import annotations

from typing import Literal, Optional

import numpy as np

from apairo_transform._dtype import float_dtype
from apairo_transform._random import Rng

_Reduction = Literal["centroid", "first", "random"]


class VoxelDownsample:
    """Voxel-grid downsampling of a point cloud.

    Partitions the point cloud into a regular grid of cubic voxels and retains
    exactly one representative point per occupied voxel.  All input channels
    (xyz + intensity / timestamp / …) are preserved in the output, in the float
    dtype of the input (float64 for an integer cloud).

    Args:
        voxel_size: Edge length of each cubic voxel cell (metres).
        max_range:  Optional range filter applied before voxelisation.
                    Points farther than ``max_range`` metres from the origin
                    are discarded.  ``None`` keeps all points.
        reduction:  How to pick the representative point per voxel.

                    * ``"centroid"`` — mean of all points in the voxel (all
                      channels).
                    * ``"first"``    — first point in input order.
                    * ``"random"``   — one uniformly random point per voxel.
    """

    def __init__(
        self,
        voxel_size: float,
        max_range: Optional[float] = None,
        reduction: _Reduction = "centroid",
        seed: Optional[int] = None,
    ) -> None:
        if voxel_size <= 0:
            raise ValueError(f"voxel_size must be positive, got {voxel_size}")
        if max_range is not None and max_range <= 0:
            raise ValueError(f"max_range must be positive, got {max_range}")
        if reduction not in ("centroid", "first", "random"):
            raise ValueError(
                f"reduction must be 'centroid', 'first', or 'random', got {reduction!r}"
            )
        self._voxel_size = float(voxel_size)
        self._max_range  = max_range
        self._reduction  = reduction
        self._rng = Rng(seed)  # used by reduction="random"

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        dtype = float_dtype(pc)
        pc = pc.astype(np.float64)
        if pc.ndim != 2 or pc.shape[1] < 3:
            raise ValueError(f"Point cloud must be (N, D>=3), got {pc.shape}")
        # A return without a position (NaN or inf xyz) belongs to no voxel: it
        # used to become a voxel of its own, with a NaN centroid.
        pc = pc[np.all(np.isfinite(pc[:, :3]), axis=1)]

        if self._max_range is not None:
            keep = np.linalg.norm(pc[:, :3], axis=1) < self._max_range
            pc = pc[keep]

        if len(pc) == 0:
            return pc.astype(dtype)

        cells = np.floor(pc[:, :3] / self._voxel_size)
        if np.abs(cells).max() >= 2**62:
            raise ValueError(
                f"Points too far for voxel_size={self._voxel_size}: a voxel "
                f"index would not fit in 64 bits. Use a larger voxel_size."
            )
        coords   = cells.astype(np.int64)
        _, inverse = np.unique(coords, axis=0, return_inverse=True)
        n_voxels = int(inverse.max()) + 1

        if self._reduction == "centroid":
            out    = np.zeros((n_voxels, pc.shape[1]), dtype=np.float64)
            counts = np.zeros(n_voxels, dtype=np.int64)
            np.add.at(out, inverse, pc)
            np.add.at(counts, inverse, 1)
            out /= counts[:, None]
            return out.astype(dtype)

        if self._reduction == "first":
            out = np.empty((n_voxels, pc.shape[1]), dtype=np.float64)
            out[inverse] = pc          # later writes win; reverse so first wins
            out_first = np.empty_like(out)
            for i in range(len(pc) - 1, -1, -1):
                out_first[inverse[i]] = pc[i]
            return out_first.astype(dtype)

        # random
        chosen = np.empty(n_voxels, dtype=np.int64)
        perm   = self._rng.permutation(len(pc))
        chosen[inverse[perm]] = perm
        return pc[chosen].astype(dtype)

    def __repr__(self) -> str:
        return (
            f"VoxelDownsample(voxel_size={self._voxel_size}, "
            f"max_range={self._max_range}, reduction={self._reduction!r})"
        )


class VoxelToCoords:
    """Quantize voxel centroid positions to integer grid indices.

    Takes a ``(N, 3+)`` float array of voxel centroid positions in metres and
    returns an ``(N, 3)`` int32 array of grid indices, suitable as the
    ``coords`` input for sparse tensor libraries such as torchsparse.

    The quantization, computed in float64, is::

        coords = floor(xyz / voxel_size).astype(int32)

    ``voxel_size`` must match the value used during preprocessing so that
    indices are consistent with the stored centroids.

    Args:
        voxel_size: Grid cell edge length in metres.

    Example::

        ds = ds.transform("voxelised", VoxelToCoords(voxel_size=0.1), output="coords")
    """

    def __init__(self, voxel_size: float) -> None:
        if voxel_size <= 0:
            raise ValueError(f"voxel_size must be positive, got {voxel_size}")
        self._voxel_size = float(voxel_size)

    def __call__(self, pc: np.ndarray) -> np.ndarray:
        pc = np.asarray(pc)
        # In float64, as VoxelDownsample bins: float32(0.7) / 0.1 is 7 in float32.
        q = np.floor(pc[:, :3].astype(np.float64) / self._voxel_size)
        info = np.iinfo(np.int32)
        with np.errstate(invalid="ignore"):
            bad = ~(np.isfinite(q) & (q >= info.min) & (q <= info.max))
        n_bad = int(bad.any(axis=1).sum())
        if n_bad:
            raise ValueError(
                f"{n_bad} point(s) have a position that is not finite or does "
                f"not fit an int32 grid index at voxel_size={self._voxel_size}; "
                f"drop them first (VoxelDownsample does)."
            )
        return q.astype(np.int32)

    def __repr__(self) -> str:
        return f"VoxelToCoords(voxel_size={self._voxel_size})"
