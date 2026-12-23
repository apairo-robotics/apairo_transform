"""Findings of the review of 2026-12-23 (GEO-02, 03, 09, 12, 13)."""
import warnings

import numpy as np
import pytest

from apairo.core.sample import Sample
from apairo_transform import CastTo, LinearInterp
from apairo_transform.label import MaskLabels, RemapLabels
from apairo_transform.pointcloud import (
    ApplyPose,
    GaussianNoise,
    RandomRotation,
    RandomScale,
    RandomTranslation,
    StackByPose,
    TransformPoints,
    VoxelDownsample,
    VoxelToCoords,
)

UTM = np.eye(4)
UTM[:3, 3] = [448251.37, 5411943.61, 120.2]
TURN = np.eye(4)
TURN[:2, :2] = [[0.8, -0.6], [0.6, 0.8]]


def _apply_pose(pc, T):
    return ApplyPose()(Sample(data={"lidar": pc, "pose": T}, timestamp=0)).data["lidar"]


def _transform_points(pc, T):
    return TransformPoints(T)(pc)


def _stack(pc, T):
    samples = [
        Sample(data={"lidar": pc, "pose": T}, timestamp=0),
        Sample(data={"lidar": pc[:0], "pose": np.eye(4)}, timestamp=1),
    ]
    return StackByPose()(samples).data["lidar"]


def test_voxel_to_coords_bins_a_float32_cloud_in_float64():
    """GEO-02: float32(0.7) / 0.1 is 7.0 in float32, 6 in float64."""
    pc = np.array([[0.7, 0.0, 0.0]], dtype=np.float32)
    assert VoxelToCoords(0.1)(pc).tolist() == [[6, 0, 0]]


@pytest.mark.parametrize("reduction", ["centroid", "first", "random"])
def test_downsampled_float32_points_keep_their_own_voxel(reduction):
    """GEO-02: VoxelDownsample then VoxelToCoords merged neighbouring voxels."""
    rng = np.random.default_rng(0)
    pc = (rng.integers(-500, 500, (20000, 3)) * 0.02).astype(np.float32)
    expected = np.unique(np.floor(pc.astype(np.float64) / 0.1).astype(np.int64), axis=0)
    coords = VoxelToCoords(0.1)(VoxelDownsample(0.1, reduction=reduction, seed=0)(pc))
    np.testing.assert_array_equal(coords, expected)


@pytest.mark.parametrize("apply", [_transform_points, _apply_pose])
def test_float32_cloud_sent_to_map_coordinates_warns(apply):
    """GEO-03: 2.5 and 2.6 m both came out at 2.39 m, without a word."""
    pc = np.array([[1.25, 2.5, 0.3, 7]], dtype=np.float32)
    with pytest.warns(UserWarning, match=r"CastTo\(np.float64\)"):
        out = apply(pc, UTM)
    assert out.dtype == np.float32  # the dtype never depends on the values


@pytest.mark.parametrize("apply", [_transform_points, _apply_pose])
def test_a_cloud_cast_to_float64_keeps_its_millimetres(apply):
    """GEO-03: the way to float64 map coordinates."""
    pc = np.array([[1.25, 2.5, 0.3, 7], [1.35, 2.6, 0.3, 9]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = apply(CastTo(np.float64)(pc), UTM)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out[:, :3] - UTM[:3, 3], pc[:, :3], atol=1e-6)


@pytest.mark.parametrize("apply", [_transform_points, _apply_pose, _stack])
def test_float32_cloud_moved_nearby_does_not_warn(apply):
    near = TURN.copy()
    near[:3, 3] = [900.0, -1500.0, 30.0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert apply(np.ones((3, 4), dtype=np.float32), near).dtype == np.float32


@pytest.mark.parametrize("apply", [_transform_points, _apply_pose, _stack])
def test_integer_cloud_is_not_truncated_by_a_pose(apply):
    """GEO-09: (1, 2, 3) turned came out [0, 2, 3]."""
    out = apply(np.array([[1, 2, 3]], dtype=np.int16), TURN)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [[-0.4, 2.2, 3.0]])


@pytest.mark.parametrize(
    "step",
    [
        RandomRotation(seed=1),
        RandomScale(seed=1),
        RandomTranslation(1.0, seed=1),
        GaussianNoise(1.0, seed=1),
    ],
    ids=lambda s: type(s).__name__,
)
def test_augmentations_of_an_integer_cloud(step):
    """GEO-09: RandomRotation truncated, the others raised UFuncTypeError."""
    pc = np.array([[10, 20, 30], [1, 1, 1]], dtype=np.int16)
    same = type(step)(seed=1) if not hasattr(step, "_sigma") else type(step)(1.0, seed=1)
    out = step(pc)
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, same(pc.astype(np.float64)))


def test_remap_and_mask_a_bool_channel():
    """GEO-12: every non-zero target became True."""
    labels = np.array([True, False])
    assert RemapLabels({0: 7, 1: 3})(labels).tolist() == [3, 7]
    assert MaskLabels({1}, ignore_value=255)(labels).tolist() == [1, 255]


@pytest.mark.parametrize(
    "dtype, expected",
    [(np.float32, np.float32), (np.float64, np.float64), (np.uint8, np.float64)],
)
def test_linear_interp_dtype_follows_the_channel(dtype, expected):
    """GEO-13: float64 between two float32 events, float32 on an exact one."""
    out = LinearInterp()(
        np.float64(0.5), np.float64(0), np.zeros(3, dtype), np.float64(1), np.ones(3, dtype)
    )
    assert out.dtype == expected
    np.testing.assert_allclose(out, 0.5)
