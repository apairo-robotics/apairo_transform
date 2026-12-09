"""Findings of the review of 2026-12-09 (group O-tr)."""
import numpy as np
import pytest

from apairo.core.sample import Sample
from apairo_transform import Se3Interp, to_torch_collate
from apairo_transform.image import Normalize, Resize, ToCHW, ToFloat
from apairo_transform.label import MaskLabels, RemapLabels
from apairo_transform.pointcloud import (
    StackByPose,
    TransformPoints,
    VoxelDownsample,
    VoxelToCoords,
)


def test_remap_uint64_negative_default_raises_not_float():
    """Review 2026-12-09: uint64 labels + default=-1 came out float64, ids rounded."""
    labels = np.array([7, 2**60 + 1], dtype=np.uint64)
    with pytest.raises(ValueError, match="uint64"):
        RemapLabels({2**60 + 1: 2**60 + 1}, default=-1)(labels)


def test_mask_uint64_negative_ignore_raises():
    """Review 2026-12-09: MaskLabels uint64 with ignore_value=-1 gave float64."""
    with pytest.raises(ValueError, match="uint64"):
        MaskLabels({1}, ignore_value=-1)(np.array([1, 2], dtype=np.uint64))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e30])
def test_voxel_to_coords_rejects_unrepresentable_points(bad):
    """Review 2026-12-09: NaN/inf/out-of-range became INT32_MIN silently."""
    pc = np.array([[bad, 0, 0], [1.0, 1, 1]])
    with pytest.raises(ValueError, match="1 point"):
        VoxelToCoords(1.0)(pc)


def test_voxel_downsample_distant_points_stay_apart():
    """Review 2026-12-09: voxel index cast to int32 merged distant points."""
    pc = np.array([[3.0e6, 0, 0, 1], [4.0e6, 0, 0, 2]])
    assert len(VoxelDownsample(0.001)(pc)) == 2


def test_se3interp_keeps_float32_dtype():
    """Review 2026-12-09: interpolated pose was float64, exact frames float32."""
    p0 = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    p1 = np.array([1, 0, 0, 0, 0, 0, 1], dtype=np.float32)
    assert Se3Interp()(0.5, 0.0, p0, 1.0, p1).dtype == np.float32
    assert Se3Interp()(0.5, 0.0, np.eye(4, dtype=np.float32), 1.0,
                       np.eye(4, dtype=np.float32)).dtype == np.float32


def test_resize_keeps_single_channel_axis():
    """Review 2026-12-09: Resize turned (H, W, 1) into (h, w)."""
    img = np.zeros((8, 8, 1), dtype=np.uint16)
    assert Resize(4, 4, method="nearest")(img).shape == (4, 4, 1)
    out = ToCHW()(ToFloat()(Resize(4, 4)(img)))
    assert out.shape == (1, 4, 4)


def test_normalize_after_tochw_raises():
    """Review 2026-12-09: Normalize accepted a CHW or 2-D input without a word.

    A CHW image whose width is 3 has the same shape tail as an HWC one and
    cannot be told apart; the others are refused."""
    chw = ToCHW()(np.zeros((5, 4, 3), dtype=np.float32))
    for bad in (chw, np.zeros((5, 3), dtype=np.float32)):
        with pytest.raises(ValueError, match="before ToCHW"):
            Normalize()(bad)


def test_stack_by_pose_names_unanchored_sample_missing_channel():
    """Review 2026-12-09: a non-anchor sample without lidar raised a bare KeyError."""
    pose = np.eye(4)
    scan = np.zeros((2, 3))
    window = [
        Sample(data={"lidar": scan, "pose": pose}),
        Sample(data={"pose": pose}),
        Sample(data={"lidar": scan, "pose": pose}),
    ]
    with pytest.raises(ValueError, match="sample 1"):
        StackByPose()(window)


def test_transforms_keep_float32_cloud():
    """Review 2026-12-09: TransformPoints and VoxelDownsample returned float64."""
    pc = np.random.default_rng(0).random((20, 4)).astype(np.float32)
    assert TransformPoints(np.eye(4))(pc).dtype == np.float32
    for red in ("centroid", "first", "random"):
        assert VoxelDownsample(0.1, reduction=red)(pc).dtype == np.float32
    assert VoxelDownsample(0.1)(pc[:0]).dtype == np.float32


def test_collate_rejects_batches_with_different_channels():
    """Review 2026-12-09: channels read on batch[0] only, others lost or KeyError."""
    torch = pytest.importorskip("torch")  # noqa: F841
    a = Sample(data={"lidar": np.zeros((2, 3), np.float32)})
    b = Sample(data={"lidar": np.zeros((2, 3), np.float32),
                     "labels": np.zeros(2, np.int64)})
    for batch in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="labels"):
            to_torch_collate(batch)
