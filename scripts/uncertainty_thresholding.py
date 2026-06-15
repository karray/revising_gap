"""Appendix uncertainty-thresholding figures (ConvNeXt-B, Swin-B).

Tests whether dropping low-confidence grid cells reduces background activation
without erasing foreground localization. For four per-cell scores -- max softmax,
normalized-entropy confidence, and cosine similarity to a foreground prototype in
logit/feature space -- we sweep threshold tau and plot Loc. and BG Act.

Pass 1 estimates foreground prototypes from correctly predicted in-box cells;
pass 2 sweeps tau.

    python scripts/uncertainty_thresholding.py --data-root /path/to/data

Writes <out>/imagenet/uncertainty_thresholding_<model>.png and .csv.
"""

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from revising_gap.data import ImageNetBBox, build_wnid_to_im1k_idx, imgnet_transform, masks_to_grids
from revising_gap.models import ConvNeXtBaseIN1K, SwinBaseIN1K
from revising_gap.uncertainty import (
    accumulate_prototypes, entropy_normalized, finalize_prototypes,
    max_softmax, merge_accumulators, sim_uncertainty,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
NUM_WORKERS = 8
THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MODELS = [("ConvNeXt", ConvNeXtBaseIN1K), ("Swin", SwinBaseIN1K)]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing imagenet1k/ (or set DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    return args


def build_prototypes(model, loader, grid_size):
    acc = None
    for images, labels, masks in tqdm(loader, desc="prototypes"):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        fg_grid, _ = masks_to_grids(masks.to(DEVICE), grid_size, margin_px=0)
        with torch.inference_mode():
            logits, patches, _ = model(images)
        batch_acc = accumulate_prototypes(logits.float(), patches.float(), labels, grid=fg_grid)
        acc = batch_acc if acc is None else merge_accumulators(acc, batch_acc)
    logit_protos, feat_protos = finalize_prototypes(acc)
    return logit_protos.to(DEVICE), feat_protos.to(DEVICE)


def cell_scores(logits, patches, logit_protos, feat_protos, grid_size):
    """Return {method: [B, G, G]} per-cell scores."""
    B = logits.shape[0]
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_feats = patches.reshape(-1, patches.size(-1))
    return {
        "max_softmax": max_softmax(logits),
        "entropy": entropy_normalized(logits),
        "logit_fg": sim_uncertainty(flat_logits, flat_logits, logit_protos).view(B, grid_size, grid_size),
        "feat_fg": sim_uncertainty(flat_feats, flat_logits, feat_protos).view(B, grid_size, grid_size),
    }


def sweep(model, loader, grid_size, logit_protos, feat_protos):
    methods = ["max_softmax", "entropy", "logit_fg", "feat_fg"]
    acc = {m: {t: {"loc_tp": 0, "loc_tot": 0, "bg_hit": 0, "bg_tot": 0} for t in THRESHOLDS}
           for m in methods}

    for images, labels, masks in tqdm(loader, desc="thresholding"):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        fg_grid, _ = masks_to_grids(masks.to(DEVICE), grid_size, margin_px=0)
        bg_grid = ~fg_grid
        has_bg = bg_grid.any(dim=-1).any(dim=-1)

        with torch.inference_mode():
            logits, patches, _ = model(images)
            correct = logits.argmax(-1) == labels.view(-1, 1, 1)
            scores = cell_scores(logits.float(), patches.float(), logit_protos, feat_protos, grid_size)

        for m in methods:
            s = scores[m]
            for t in THRESHOLDS:
                valid = s > t
                a = acc[m][t]
                a["loc_tp"] += (correct & fg_grid & valid).sum().item()
                a["loc_tot"] += fg_grid.sum().item()
                a["bg_hit"] += ((correct & bg_grid & valid).any(dim=-1).any(dim=-1) & has_bg).sum().item()
                a["bg_tot"] += has_bg.sum().item()

    rows = []
    for m in methods:
        for t in THRESHOLDS:
            a = acc[m][t]
            rows.append({
                "method": m, "tau": t,
                "loc": a["loc_tp"] / max(a["loc_tot"], 1),
                "bg_act": a["bg_hit"] / max(a["bg_tot"], 1),
            })
    return pd.DataFrame(rows)


def plot(df, model_name, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in df["method"].unique():
        sub = df[df["method"] == m]
        axes[0].plot(sub["tau"], sub["loc"] * 100, marker="o", label=m)
        axes[1].plot(sub["tau"], sub["bg_act"] * 100, marker="o", label=m)
    axes[0].set(title=f"{model_name}: Loc.", xlabel=r"$\tau$", ylabel="%")
    axes[1].set(title=f"{model_name}: BG Act.", xlabel=r"$\tau$", ylabel="%")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out_dir / f"uncertainty_thresholding_{model_name.lower()}.png"
    fig.savefig(out, dpi=150)
    print(f"  saved {out}")


def main():
    args = parse_args()
    imagenet_root = args.data_root / "imagenet1k"
    out_dir = args.out / "imagenet"
    out_dir.mkdir(parents=True, exist_ok=True)

    wnid_to_idx = build_wnid_to_im1k_idx(imagenet_root / "LOC_synset_mapping.txt")
    ds = ImageNetBBox(
        img_dir=imagenet_root / "ILSVRC/Data/CLS-LOC/val",
        annotation_dir=imagenet_root / "ILSVRC/Annotations/CLS-LOC/val",
        wnid_to_idx=wnid_to_idx, transform=imgnet_transform,
    )
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0,
    )

    for name, build in MODELS:
        model = build().eval().to(DEVICE)
        grid_size = model.grid_size
        logit_protos, feat_protos = build_prototypes(model, loader, grid_size)
        df = sweep(model, loader, grid_size, logit_protos, feat_protos)
        df.insert(0, "model", name)
        df.to_csv(out_dir / f"uncertainty_thresholding_{name.lower()}.csv", index=False)
        plot(df, name, out_dir)
        model.cpu()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
