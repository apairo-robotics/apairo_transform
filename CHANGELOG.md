# Changelog

## [0.3.2] - Unreleased

Found by the review of 2026-12-09, each with a test built from its
reproduction.

### Fixed

- `RemapLabels` / `MaskLabels` raise a `ValueError` naming the dtype when no
  integer type holds the labels and the target values (uint64 with -1),
  instead of returning float64 with ids rounded above 2**53.
- `VoxelToCoords` raises a `ValueError` giving the number of points whose
  position is not finite or does not fit an int32 index, instead of writing
  INT32_MIN.
- `VoxelDownsample` indexes voxels in int64 (and raises past 2**62 cells), so
  distant points with a small voxel_size no longer merge.
- `Se3Interp` returns the float dtype of its inputs (float32 poses stay
  float32 between events as on exact frames); integer inputs stay float64.
- `Resize` keeps the channel axis of an (H, W, 1) image, so Resize -> ToFloat
  -> ToCHW works on depth and masks.
- `Normalize` raises a `ValueError` on input that is not (H, W, 3) (a CHW
  image, a 2-D array) and says to apply it before `ToCHW`.
- `StackByPose` raises a `ValueError` naming the window sample and channel
  that is missing (and pointing to `synchronize()`) instead of a bare
  `KeyError`.
- `TransformPoints` and `VoxelDownsample` (all reductions, empty result
  included) keep a float32/float16 input dtype instead of returning float64;
  integer clouds still come out float64.
  **Changed for map coordinates:** 0.3.1 returned float64 from
  `TransformPoints`, so a float32 cloud moved to UTM kept its centimetres; it
  now needs `CastTo(np.float64)` first (see the next section).
- `to_torch_collate` raises a `ValueError` naming the differing channels when
  samples of a batch do not carry the same ones, instead of dropping a channel
  or raising a bare `KeyError`.

Found by the review of 2026-12-23:

- One dtype rule over the package: steps compute in float64 and return the
  float dtype they were given, float64 for integers; it never depends on the
  values (README, *Point cloud — dtypes*).
  - `VoxelToCoords` divides in float64. On a float32 cloud it could give the
    neighbouring voxel (0.7 at 0.1 m: 7 instead of 6), merging voxels that
    `VoxelDownsample` had kept apart.
  - `TransformPoints` and `ApplyPose` warn when they send a float32 cloud more
    than 16 km away, where float32 rounds positions by over a millimetre (0.5 m
    at a UTM northing). `CastTo(np.float64)` before them keeps the precision.
  - `ApplyPose`, `StackByPose`, `AccumulateFrames` and `RandomRotation` return
    float64 for an integer cloud instead of truncating the moved points;
    `RandomScale`, `RandomTranslation` and `GaussianNoise` accept one instead
    of raising.
  - `LinearInterp` returns the float dtype of its inputs, like `Se3Interp`.
- `RemapLabels` and `MaskLabels` on a bool channel return integer labels
  instead of turning every non-zero target into True.

### Documentation

- `StackByPose` puts the anchor's points first, and a per-point `labels`
  channel covers the anchor only; use `output="lidar_acc"` to keep `lidar` and
  `labels` aligned (docstring and README).

### From running on public datasets (2026-12-09)

- Se3Interp now refuses zero-norm and non-finite quaternions with an explicit
  error instead of returning a garbage pose.
- Se3Interp shape error now names the accepted forms and says to select the
  pose columns.

## [0.3.1] - 2026-11-10

A code review of 0.3.0. The geometry was checked against scipy and is right
(quaternion order, transform direction, slerp, stacking by pose); the defects
were in randomness, array types and one example.

### Fixed

- **Random transforms no longer repeat themselves across `DataLoader`
  workers.** Each built its generator in the constructor, so every worker held
  a copy of the same state: two workers drew the same "random" rotations, and
  every epoch replayed them, with or without a seed. The generator is now
  created where it is used, once per process and per worker epoch. With a
  seed, the main process draws what it drew before; inside a worker the seed
  is combined with the worker's own, so a run under `torch.manual_seed` is
  reproducible while workers and epochs differ. Affects `RandomRotation`,
  `RandomFlip`, `RandomScale`, `RandomTranslation`, `GaussianNoise`,
  `RandomPointDrop`, `RandomSubsample` and `ShufflePoints`.
- **`Resize` keeps the image's dtype.** It cast its result to `uint8`: a float
  image in [0, 1] became all zeros, a 16-bit depth wrapped modulo 256. Its
  docstring now says `width` x `height`, and that label images need
  `method="nearest"`.
- **`RemapLabels` and `MaskLabels` hold the values asked for.** A target or
  ignore value that did not fit the labels' type wrapped under numpy 1.26 (300
  written as 44 in `uint8`, 255 as -1 in `int8`) and raised under numpy 2. The
  result is widened to the next integer type that holds them.
- **`RandomSubsample`, `CastTo` and `RemapLabels` can be saved in a deployed
  chain** (`ds.inference(...).save()`), like the other transforms kept at
  inference.
- A zero quaternion (an uninitialised pose) raises an error naming the pose,
  in `PoseTo4x4` and `Se3Interp`; it gave a NaN rotation.
- `VoxelDownsample` drops points without a position (NaN or infinite xyz);
  each became a voxel with a NaN centroid. `reduction="random"` takes a
  `seed`.
- `TransformPoints` keeps its own copy of the matrix.
- `examples/compose.py` filtered and subsampled the cloud but not its
  per-point labels, so label `i` no longer described point `i`. It now applies
  one selection to both, and the README says why (*Points with per-point
  labels*).

### Changed

- **`RangeFilter` has no upper bound by default.** `max` defaulted to 50.0, so
  `RangeFilter(min=1.0)` also removed everything beyond 50 m and
  `RangeFilter(min=60.0)` failed. Pass `max=50.0` to keep the old behaviour.
- `RangeFilter` and `HeightFilter` are documented as `[min, max)`, which is
  what they do; they were documented as `[min, max]`.

## [0.3.0] - 2026-11-09

First release on PyPI.
