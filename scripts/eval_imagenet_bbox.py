"""Table 1: ImageNet-1K bounding-box evaluation of dense class-score maps.

For each of the five pretrained timm classifiers we forward three inputs --
unmodified, background-occluded (w/o BG), foreground-occluded (w/o FG) -- and
score the dense readout against ILSVRC boxes projected to the model grid.

    python scripts/eval_imagenet_bbox.py --data-root /path/to/data

Writes <out>/imagenet/bbox_agg.csv and <out>/imagenet/bbox_per_class.csv and
prints the Table 1 columns. ``--data-root`` defaults to the DATA_ROOT env var.
"""

import argparse
import gc
import json
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from revising_gap.data import ImageNetBBox, build_wnid_to_im1k_idx, imgnet_transform, masks_to_grids
from revising_gap.metrics import compute_batch_stats, compute_metrics, merge_stats
from revising_gap.models import IMAGENET_BASELINES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 8
TOP_NS = [1, 5]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing imagenet1k/ (or set DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=Path("results"),
                    help="directory for output CSVs")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    return args


def main():
    args = parse_args()
    imagenet_root = args.data_root / "imagenet1k"
    out_dir = args.out / "imagenet"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(imagenet_root / "real.json") as f:
        real_val_labels = json.load(f)
    wnid_to_idx = build_wnid_to_im1k_idx(imagenet_root / "LOC_synset_mapping.txt")

    ds = ImageNetBBox(
        img_dir=imagenet_root / "ILSVRC/Data/CLS-LOC/val",
        annotation_dir=imagenet_root / "ILSVRC/Annotations/CLS-LOC/val",
        wnid_to_idx=wnid_to_idx,
        transform=imgnet_transform,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0,
    )

    agg_rows, class_rows = [], []
    for name, build in IMAGENET_BASELINES:
        model = build().eval().to(DEVICE)
        grid_size = model.grid_size

        stats = {}
        global_idx = 0
        for images, labels, masks in tqdm(loader, desc=f"Evaluating {name}"):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            B = labels.size(0)
            batch_real = real_val_labels[global_idx:global_idx + B]
            global_idx += B

            fg_grid, blocky = masks_to_grids(masks, grid_size, margin_px=0)

            with torch.inference_mode():
                img_lvl_logits = model.model(images)
                full_logits, _, _ = model(images)
                fg_logits, _, _ = model(images * blocky)
                bg_logits, _, _ = model(images * ~blocky)

            batch_stats = compute_batch_stats(
                full_logits, fg_logits, bg_logits, fg_grid, labels, TOP_NS,
                img_lvl_logits=img_lvl_logits, real_labels=batch_real,
            )
            stats = merge_stats(stats, batch_stats)

        metrics = compute_metrics(stats)
        for key, vals in metrics.items():
            if "per_class" in key:
                top_n = key.replace("_per_class", "")
                for c, v in vals.items():
                    class_rows.append({"model": name, "top_n": top_n, "class": c, **v})
            else:
                agg_rows.append({"model": name, "top_n": key, **vals})

        model.cpu()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "bbox_agg.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out_dir / "bbox_per_class.csv", index=False)

    # ---- Table 1 ----
    top1 = agg_df[agg_df["top_n"] == "top1"].set_index("model")
    top5 = agg_df[agg_df["top_n"] == "top5"].set_index("model")
    table = pd.DataFrame({
        "Top-1 Acc.": top1["img_acc"],
        "Top-5 Acc.": top5["img_acc"],
        "FG Det.": top1["fg_hit"],
        "Loc.": top1["loc"],
        "Loc. (w/o BG)": top1["loc_nobg"],
        "BG Act.": top1["bg_hit"],
        "BG Act. (w/o FG)": top1["bg_hit_nofg"],
        "ReaL Acc.": top1["real_hit"],
        "ReaL Rec.": top1["real_spatial_acc"],
    }) * 100
    print("\nTable 1 — ImageNet bounding-box evaluation (%)\n")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
