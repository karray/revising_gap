"""Appendix class-level context diagnostics (Tables `cnn-bg-delta`, `vit-bg-classes`).

Pure post-processing of the per-class CSV from scripts/eval_imagenet_bbox.py:
  * Per-architecture classes ranked by Delta = BG Act.(w/o FG) - BG Act.
    (foreground occlusion *increasing* background target predictions).
  * Classes whose BG Act.(w/o FG) stays near 100% -- context is diagnostic.

    python scripts/class_diagnostics.py --data-root /path/to/data
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing imagenet1k/ (for class names)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    return args


def main():
    args = parse_args()
    imagenet_root = args.data_root / "imagenet1k"
    out_dir = args.out / "imagenet"

    with open(imagenet_root / "imagenet_class_index.json") as f:
        labels = [v[1] for v in json.load(f).values()]

    df = pd.read_csv(out_dir / "bbox_per_class.csv")
    df = df[df["top_n"] == "top1"].copy()
    df["class_name"] = df["class"].map(lambda c: labels[int(c)])
    pct = ["loc", "fg_hit", "bg_hit", "bg_hit_nofg"]
    df[pct] = df[pct] * 100

    # ---- Delta table (CNN foreground-occlusion inversion) ----
    cnn = df[df["model"] == "ResNet-50"].copy()
    cnn["delta"] = cnn["bg_hit_nofg"] - cnn["bg_hit"]
    delta_top = cnn.sort_values("delta", ascending=False).head(20)
    print("\nResNet-50 classes by Delta = BG Act.(w/o FG) - BG Act.\n")
    print(
        delta_top[["class", "class_name", "loc", "fg_hit", "bg_hit", "bg_hit_nofg", "delta"]]
        .round(1).to_string(index=False)
    )

    # ---- Persistent-context classes (near-100% BG Act. w/o FG across models) ----
    persistent = (
        df[df["bg_hit_nofg"] >= 95.0]
        .sort_values(["model", "bg_hit_nofg"], ascending=[True, False])
    )
    print("\nClasses with BG Act.(w/o FG) >= 95% (context highly diagnostic)\n")
    print(
        persistent[["model", "class_name", "loc", "fg_hit", "bg_hit", "bg_hit_nofg"]]
        .round(1).to_string(index=False)
    )


if __name__ == "__main__":
    main()
