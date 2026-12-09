"""Remap or mask semantic labels at dataset access time.

Shows how :class:`RemapLabels` and :class:`MaskLabels` integrate with apairo
datasets.  Transforms are applied lazily — no data is rewritten on disk.

The default mappings collapse the dataset's classes to coarse categories
(void / ground / vegetation / obstacle, plus sky on Rellis-3D) or keep only the
traversable subset.

Supported datasets: rellis, semantic_kitti.

Usage::

    python examples/labels.py /data/RELLIS
    python examples/labels.py /data/semantic_kitti --dataset semantic_kitti --mode mask
"""

import argparse
from collections import Counter

from apairo.dataset.rellis.dataset import Rellis3DDataset
from apairo.dataset.semantic_kitti.dataset import SemanticKittiDataset

from _coarse import RELLIS_COARSE, SEMANTIC_KITTI_COARSE
from apairo_transform.label import RemapLabels, MaskLabels

DATASETS = {
    "rellis": Rellis3DDataset,
    "semantic_kitti": SemanticKittiDataset,
}

# SemanticKITTI: keep road + terrain + vegetation; ignore everything else
SEMANTIC_KITTI_KEEP = {40, 44, 48, 49, 60, 70, 71, 72}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("root", help="Dataset root (the folder that contains Rellis-3D/ or sequences/).")
    p.add_argument("--dataset", choices=DATASETS, default="rellis")
    p.add_argument("--labels-key", default="labels")
    p.add_argument(
        "--mode",
        choices=["remap", "mask"],
        default="remap",
        help="'remap' collapses classes; 'mask' ignores all but a kept subset.",
    )
    p.add_argument("--n-frames", type=int, default=5)
    args = p.parse_args()

    dataset_cls = DATASETS[args.dataset]
    ds = dataset_cls(args.root, keys=[args.labels_key])

    if args.mode == "remap":
        mapping = RELLIS_COARSE if args.dataset == "rellis" else SEMANTIC_KITTI_COARSE
        ds = ds.transform(args.labels_key, RemapLabels(mapping))
        desc = f"RemapLabels ({len(mapping)} rules)"
    else:
        keep = {1, 3, 10, 23, 31, 33} if args.dataset == "rellis" else SEMANTIC_KITTI_KEEP
        ds = ds.transform(args.labels_key, MaskLabels(keep=keep, ignore_value=255))
        desc = f"MaskLabels(keep={sorted(keep)})"

    print(f"Dataset   : {dataset_cls.__name__}")
    print(f"Root      : {args.root}")
    print(f"Transform : {desc}")
    print()

    for i in range(min(args.n_frames, len(ds))):
        sample = ds[i]
        labels = sample.data[args.labels_key]
        counts = Counter(labels.tolist())
        unique = sorted(counts)
        print(f"  frame {i:04d} | unique classes: {unique}")


if __name__ == "__main__":
    main()
