"""Table 3: MS-COCO evaluation of the trained linear heads.

For each frozen backbone we attach its trained linear head, apply it at every
spatial cell, and score the dense readout against segmentation masks projected
to the model grid (unmodified, w/o BG, w/o FG inputs). Run
scripts/coco_train_heads.py first (same --data-root / --out).

    python scripts/coco_eval.py --data-root /path/to/data

Writes <out>/coco/coco_agg.csv and <out>/coco/coco_per_class.csv and prints the
Table 3 columns.
"""

import argparse
import gc
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from revising_gap.coco import CocoMaskDataset
from revising_gap.data import masks_to_grids
from revising_gap.metrics import compute_batch_stats, compute_metrics, merge_stats
from revising_gap.models import COCO_BACKBONES, GAPHead

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 8
TOP_NS = [1, 5]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing coco/ (or set DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    return args


def main():
    args = parse_args()
    coco_root = args.data_root / "coco"
    out_dir = args.out / "coco"
    heads_dir = out_dir / "heads"

    val_img = coco_root / "val2017"
    filtered_val = out_dir / "filtered_val"
    category_path = out_dir / "filtered_train" / "categories.json"

    ds = CocoMaskDataset(val_img, filtered_val, category_path=category_path)
    n_classes = ds.n_classes
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0,
    )

    agg_rows, class_rows = [], []
    for name, build in COCO_BACKBONES:
        ckpt_path = heads_dir / f"{name.replace('/', '-')}_head.pth"
        if not ckpt_path.exists():
            print(f"{name}: no head checkpoint, skipping (run coco_train_heads.py)")
            continue

        backbone = build()
        model = GAPHead(feat_dim=backbone.feat_dim, num_classes=n_classes, backbone=backbone)
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        model = model.eval().to(DEVICE)
        grid_size = model.grid_size

        stats = {}
        for batch in tqdm(loader, desc=f"Evaluating {name}"):
            images = batch["image"].to(DEVICE, non_blocking=True)
            labels = batch["label"].to(DEVICE, non_blocking=True)
            masks = batch["mask"].bool().to(DEVICE, non_blocking=True)

            fg_grid, blocky = masks_to_grids(masks, grid_size, min_occupy=0.5)

            with torch.inference_mode():
                full_logits, _, img_lvl_logits = model(images)
                fg_logits, _, _ = model(images * blocky)
                bg_logits, _, _ = model(images * ~blocky)

            batch_stats = compute_batch_stats(
                full_logits, fg_logits, bg_logits, fg_grid, labels, TOP_NS,
                img_lvl_logits=img_lvl_logits,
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
        del model, backbone
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(out_dir / "coco_agg.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out_dir / "coco_per_class.csv", index=False)

    top1 = agg_df[agg_df["top_n"] == "top1"].set_index("model")
    top5 = agg_df[agg_df["top_n"] == "top5"].set_index("model")
    table = pd.DataFrame({
        "Top-1 Acc.": top1["img_acc"],
        "Top-5 Acc.": top5["img_acc"],
        "FG Det.": top1["fg_hit"],
        "Loc.": top1["loc"],
        "BG Act.": top1["bg_hit"],
        "BG Act. (w/o FG)": top1["bg_hit_nofg"],
    }) * 100
    print("\nTable 3 — MS-COCO evaluation (%)\n")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
