# apairo-transform

Runtime transforms and augmentations for [apairo](https://github.com/apairo-robotics/apairo) datasets — applied lazily at access time, with no data written to disk.

Unlike [apairo-preprocess](https://github.com/apairo-robotics/apairo_preprocess) (offline, disk-bound), transforms are registered on a dataset and executed on every `__getitem__` call.

---

## Installation

```bash
pip install apairo-transform
pip install "apairo-transform[image]"   # Resize, with OpenCV
pip install "apairo-transform[torch]"   # to_torch_collate, to_tensors
```

Requires Python ≥ 3.11, numpy and apairo ≥ 0.9. No other hard dependencies.

---

## Transforms

### Point cloud — filter & downsample

| Class | Description |
|---|---|
| `RangeFilter(min, max)` | Keep points whose distance from the origin is within `[min, max)` metres (no bound by default) |
| `RandomSubsample(n)` | Randomly subsample to at most `n` points |
| `ShufflePoints()` | Randomly permute the point order |
| `ChannelSelect(channels)` | Select a subset of columns (e.g. `[0,1,2]` for xyz only) |
| `VoxelDownsample(voxel_size)` | In-memory voxel-grid downsampling — one representative point per voxel |

### Point cloud — temporal accumulation

| Class | Description |
|---|---|
| `StackByPose(lidar, pose, output, time_channel)` | Reducer for `ds.window()`: densify the anchor scan by stacking every scan of its window, each placed into the anchor's ego frame via its pose |
| `ApplyPose(lidar, pose)` | Move one scan into the world frame with its own pose |

Accumulation is a window of frames reduced to one sample. The window is
computed by index, so the result stays correct under shuffling, with several
`DataLoader` workers, and never mixes two sequences:

```python
from apairo_transform import StackByPose

ds = ds.window(size=5, stride=1, reduce=StackByPose(lidar="lidar", pose="pose"))
```

On an asynchronous dataset, synchronize the scan and the pose first
(`ds.synchronize(reference="lidar", method={"pose": Se3Interp()})`).

> **`AccumulateFrames` is deprecated (0.3).** It kept a rolling buffer, so it
> only worked on a sequential pass and needed `.reset()` between sequences.
> Replace `ds.transform(AccumulateFrames(lidar, pose, num_frames=5, stride=1))`
> with `ds.window(size=5, stride=1, reduce=StackByPose(lidar, pose))`: same
> cloud, no state. It will be removed in a later release.

### Point cloud — dtypes

Every step computes in float64 and returns the float dtype it was given:
float32 in, float32 out. An integer cloud comes out float64 from the steps that
compute (a step that only selects or mirrors points returns the dtype it was
given). The output dtype never depends on the values.

float32 has a step of 0.5 m at a UTM northing (5 000 km), so a float32 cloud
sent to map coordinates loses its centimetres; `TransformPoints` and `ApplyPose`
warn when the translation passes 16 km. To keep them, cast the cloud first:

```python
from apairo_transform import ApplyPose, CastTo

ds = ds.transform("lidar", CastTo(np.float64), in_place=False)
ds = ds.transform(ApplyPose(lidar="lidar", pose="pose"), in_place=False)
```

`StackByPose` stays near the anchor frame and needs no cast.

### Point cloud — augmentation

| Class | Description |
|---|---|
| `RandomRotation(axis, max_angle)` | Rotate xyz by a random angle around `"x"`, `"y"`, `"z"`, or full `"so3"` |
| `RandomFlip(axis, p)` | Mirror along `"x"` or `"y"` with probability `p` |
| `RandomScale(range)` | Scale xyz uniformly by a random factor in `range` |
| `RandomTranslation(sigma)` | Translate all points by a random vector drawn from N(0, σ²) |
| `GaussianNoise(sigma)` | Add independent per-point Gaussian noise to xyz |
| `RandomPointDrop(p)` | Drop each point independently with probability `p` |

### Pose

| Class | Description |
|---|---|
| `PoseTo4x4()` | Convert `(N,7)` [tx ty tz qx qy qz qw] or `(N,6)` [tx ty tz rx ry rz] to `(N,4,4)` |
| `InvertPose()` | Closed-form rigid inverse of a `(4,4)` or `(N,4,4)` homogeneous matrix |

### Label

| Class | Description |
|---|---|
| `RemapLabels(mapping)` | Remap integer class IDs via a `{old: new}` dictionary |
| `MaskLabels(keep, ignore_value)` | Set any label not in `keep` to `ignore_value` (default 255) |

### Interpolation — for `ds.synchronize()`

Value-level strategies implementing the `apairo.Interpolator` contract:
instead of matching an existing event, the value is *synthesized* at the
reference instant from its two bracketing events. Continuous signals only.

| Class | Description |
|---|---|
| `LinearInterp()` | Linear blend between the bracketing values (commands, IMU, scalars) |
| `Se3Interp()` | SE(3) pose interpolation — lerp translation + shortest-path slerp rotation; accepts `(7,)` [tx ty tz qx qy qz qw] or `(4,4)` |

```python
from apairo_transform.interp import LinearInterp, Se3Interp

ds_sync = ds.synchronize(
    reference="velodyne_0",
    method={
        "gicp_poses": Se3Interp(),     # pose interpolated at each lidar instant
        "cmd":        LinearInterp(),
    },                                  # unlisted channels -> "latest"
)
```

---

## Quickstart

### Registering transforms on a dataset

Transforms are registered on a dataset channel and applied lazily on every `__getitem__`.

```python
from apairo.dataset.rellis import Rellis3DDataset
from apairo_transform import RangeFilter, RandomSubsample, ChannelSelect

# The dataset root: the folder that contains Rellis-3D/, not a sequence folder.
ds = Rellis3DDataset("/data/RELLIS", keys=["lidar"])
# one sequence only: ds = ds.filter_sequences(["00000"])

ds = ds.transform("lidar", RangeFilter(max=50.0), in_place=False)
ds = ds.transform("lidar", RandomSubsample(8192), in_place=False)
ds = ds.transform("lidar", ChannelSelect([0, 1, 2]), in_place=False)   # xyz only

sample = ds[0]
# sample.data["lidar"] -> np.ndarray (N, 3), N ≤ 8192, range < 50 m
```

Multiple calls on the same key compose in order, and each returns the
dataset to use next: assign it (`ds = ds.transform(...)`).

Chain `transform()` calls to build a dataset. Use
[`Compose`](https://github.com/apairo-robotics/apairo) from apairo core to
name an operation made of several transforms, so it can be reused as one
step, in a dataset or on a bare array:

```python
from apairo.core import Compose
from apairo_transform import RangeFilter, RandomSubsample, ChannelSelect

clean_lidar = Compose([
    RangeFilter(max=50.0),
    RandomSubsample(8192),
    ChannelSelect([0, 1, 2]),
])

ds = ds.transform("lidar", clean_lidar, in_place=False)
points = clean_lidar(raw_points)        # the same operation, outside a dataset
```

### Augmentation pipeline for training

```python
from apairo.core import Compose
from apairo.dataset.rellis import Rellis3DDataset
from apairo_transform import (
    RangeFilter, RandomRotation, RandomFlip,
    RandomScale, GaussianNoise, RandomPointDrop,
)

ds = Rellis3DDataset("/data/RELLIS", keys=["lidar"])

ds = ds.transform("lidar", Compose([
    RangeFilter(max=50.0),
    RandomRotation(axis="z"),           # yaw-only for outdoor LiDAR
    RandomFlip(axis="x", p=0.5),
    RandomScale(range=(0.95, 1.05)),
    GaussianNoise(sigma=0.01),
    RandomPointDrop(p=0.05),
]), in_place=False)
```

Without a `seed` each transform draws fresh entropy.  When you do pass seeds
for reproducibility, give each transform its own: two transforms built with the
same seed draw the same numbers, so their effects are tied (for example the
flip would happen exactly when the rotation angle is negative).
`np.random.SeedSequence(seed).generate_state(n)` derives `n` distinct seeds
from one.

### Points with per-point labels

A transform registered on one channel sees that channel only. A step that
drops or reorders points (`RangeFilter`, `HeightFilter`, `BoxFilter`,
`RandomSubsample`, `RandomPointDrop`, `ShufflePoints`, `VoxelDownsample`)
registered on `"lidar"` leaves a per-point `"labels"` channel untouched: the
cloud loses points and the labels do not, so label `i` no longer describes
point `i`. Apply one selection to both, in a sample-level step:

```python
in_range = RangeFilter(max=50.0)

def keep_in_range(sample):
    keep = in_range.compute_mask(sample.data["lidar"])
    sample.data["lidar"] = sample.data["lidar"][keep]
    sample.data["labels"] = sample.data["labels"][keep]
    return sample

ds = ds.transform(keep_in_range, in_place=False)
```

`examples/compose.py` does this with a subsample as well.

`StackByPose` has the same limit. The points of the anchor (the newest frame)
come first in the stacked cloud, then those of each older frame, and a
per-point `"labels"` channel is the anchor's own: it covers only the first
points of the stack. Write the stack to its own channel, so that `lidar` and
`labels` stay aligned and the stacked cloud sits beside them:

```python
ds = ds.window(size=5, reduce=StackByPose(output="lidar_acc"))
# lidar and labels: the anchor frame, aligned
# lidar_acc: the anchor's points first, then the older frames'
```

### Label remapping

```python
from apairo.dataset.rellis import Rellis3DDataset
from apairo_transform import RemapLabels, MaskLabels

ds = Rellis3DDataset("/data/RELLIS", keys=["labels"])

# Collapse the Rellis-3D classes (22 ids in the official ontology) to 4
# coarse categories; ids not listed become 255 (here: void)
COARSE = {1: 1, 3: 1, 10: 1, 23: 1, 31: 1, 33: 1,         # ground: dirt, grass, asphalt, concrete, puddle, mud
          4: 2, 19: 2,                                      # vegetation: tree, bush
          5: 3, 6: 3, 8: 3, 9: 3, 12: 3, 15: 3, 17: 3,
          18: 3, 27: 3, 34: 3,                              # obstacle: pole, water, vehicle, object, building, ...
          7: 4}                                             # sky

ds = ds.transform("labels", RemapLabels(COARSE, default=255), in_place=False)
ds = ds.transform("labels", MaskLabels(keep={1, 2, 3, 4}, ignore_value=255), in_place=False)
```

### Pose conversion

```python
from apairo.dataset.rellis import Rellis3DDataset
from apairo_transform import PoseTo4x4, InvertPose

ds = Rellis3DDataset("/data/RELLIS", keys=["poses"])

# poses channel: (3, 4) → pad to (4, 4) and invert
ds = ds.transform("poses", PoseTo4x4(), in_place=False)
ds = ds.transform("poses", InvertPose(), in_place=False)
```

### Voxel downsampling at access time

Unlike `VoxelisePointCloud` in apairo-preprocess (which saves to disk once), `VoxelDownsample` runs in memory on every access — useful for dynamic voxel sizes or when disk space is constrained.

```python
from apairo_transform import VoxelDownsample

ds = ds.transform("lidar", VoxelDownsample(voxel_size=0.1, max_range=50.0), in_place=False)
```

---

## Examples

Ready-to-run scripts in [`examples/`](examples/):

```bash
# Filter + subsample a LiDAR channel
python examples/pointcloud.py /data/RELLIS/00000

# Remap or mask semantic labels
python examples/labels.py /data/RELLIS/00000 --mode remap

# Full multi-channel pipeline with Compose
python examples/compose.py /data/RELLIS/00000

# Augmentation pipeline — prints before/after statistics per frame
python examples/augmentation.py /data/RELLIS/00000 --rotation-axis z --drop-p 0.05
```

---

## Relationship to apairo-preprocess

| | apairo-transform | apairo-preprocess |
|---|---|---|
| **When** | At access time (lazy) | Offline, once |
| **Output** | In-memory array | Files on disk |
| **Deps** | numpy only | numpy, scipy, KISS-ICP, … |
| **Use case** | Training loops, augmentation | Dataset preparation |

Both packages are complementary: run apairo-preprocess once to produce derived channels (odometry, traversability, voxelised coordinates), then use apairo-transform at training time to augment and normalise the data.

---

## License

MIT
