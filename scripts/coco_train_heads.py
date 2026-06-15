"""Train the MS-COCO linear heads (prerequisite for Table 3).

End-to-end from raw COCO: filter annotations, cache multi-hot labels, then for
each frozen backbone extract GAP features once (cached automatically) and train
a linear head with single-positive cross-entropy.

    python scripts/coco_train_heads.py --data-root /path/to/data

Writes one checkpoint per backbone to <out>/coco/heads/<name>_head.pth.
``--data-root`` defaults to the DATA_ROOT env var.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from revising_gap.coco import (
    CocoMultiLabelDataset, build_annotation_index, precompute_multi_hot,
)
from revising_gap.features import extract_gap_features, train_gap_head
from revising_gap.models import COCO_BACKBONES, GAPHead

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 500


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing coco/ (or set DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=64,
                    help="batch size for backbone feature extraction")
    ap.add_argument("--coco-ann-dir", type=Path, default=None,
                    help="directory holding instances_{train,val}2017.json "
                         "(auto-detected under coco/ if omitted)")
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    return args


def resolve_ann_dir(coco_root: Path, override: Path | None) -> Path:
    """Locate the COCO instances JSON directory across common layouts."""
    candidates = [override] if override else [
        coco_root / "annotations",
        coco_root / "annotations_trainval2017" / "annotations",
    ]
    for c in candidates:
        if c and (c / "instances_train2017.json").exists():
            return c
    raise FileNotFoundError(
        f"Could not find instances_train2017.json under {coco_root}; "
        "pass --coco-ann-dir explicitly."
    )


def prepare_annotations(coco_root: Path, out_dir: Path, ann_dir: Path):
    """Filter annotations and cache multi-hot labels (idempotent)."""
    train_img = coco_root / "train2017"
    val_img = coco_root / "val2017"
    train_ann = ann_dir / "instances_train2017.json"
    val_ann = ann_dir / "instances_val2017.json"

    filtered_train = out_dir / "filtered_train"
    filtered_val = out_dir / "filtered_val"
    if not filtered_train.exists():
        build_annotation_index(train_ann, filtered_train)
    if not filtered_val.exists():
        build_annotation_index(val_ann, filtered_val)

    category_path = filtered_train / "categories.json"
    train_ds = CocoMultiLabelDataset(train_img, filtered_train)
    val_ds = CocoMultiLabelDataset(val_img, filtered_val, category_path=category_path)

    mhot_train_path = out_dir / "multi_hot_train.npy"
    mhot_val_path = out_dir / "multi_hot_val.npy"
    mhot_train = precompute_multi_hot(train_ds, mhot_train_path) if not mhot_train_path.exists() \
        else np.load(mhot_train_path)
    mhot_val = precompute_multi_hot(val_ds, mhot_val_path) if not mhot_val_path.exists() \
        else np.load(mhot_val_path)
    return train_ds, val_ds, mhot_train, mhot_val


def main():
    args = parse_args()
    coco_root = args.data_root / "coco"
    out_dir = args.out / "coco"
    features_dir = out_dir / "gap_features"
    heads_dir = out_dir / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)

    ann_dir = resolve_ann_dir(coco_root, args.coco_ann_dir)
    train_ds, val_ds, mhot_train, mhot_val = prepare_annotations(coco_root, out_dir, ann_dir)
    n_classes = train_ds.n_classes

    train_mhot = torch.from_numpy(mhot_train).float()
    val_mhot = torch.from_numpy(mhot_val).float()
    val_labels = torch.from_numpy(mhot_val.argmax(axis=1))  # fixed positive label

    summary = {}
    for name, build in COCO_BACKBONES:
        tag = name.replace("/", "-")
        ckpt_path = heads_dir / f"{tag}_head.pth"
        if ckpt_path.exists():
            print(f"{name}: head exists, skipping")
            continue

        backbone = build()
        feat_dim = backbone.feat_dim

        train_feat = extract_gap_features(
            backbone, train_ds, DEVICE, batch_size=args.batch_size,
            cache_path=features_dir / f"{tag}_train.npy",
        )
        val_feat = extract_gap_features(
            backbone, val_ds, DEVICE, batch_size=args.batch_size,
            cache_path=features_dir / f"{tag}_val.npy",
        )

        head = GAPHead(feat_dim=feat_dim, num_classes=n_classes)
        head, history = train_gap_head(
            head, train_feat, train_mhot, val_feat, val_mhot, val_labels,
            device=DEVICE, epochs=args.epochs,
        )
        torch.save(head.state_dict(), ckpt_path)
        best = max(history, key=lambda h: h["val_cls_acc"])
        summary[name] = best["val_cls_acc"]
        print(f"{name}: best val top-1 = {best['val_cls_acc']:.4f} (epoch {best['epoch']})")

    if summary:
        print("\nTrained heads:")
        for name, acc in summary.items():
            print(f"  {name:<20} val top-1 {acc*100:.1f}%")
    print(f"\nHeads in {heads_dir}. Run scripts/coco_eval.py for Table 3.")


if __name__ == "__main__":
    main()
