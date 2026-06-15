"""Appendix Table: nonlinear-head and [CLS] controls (ImageNet bbox protocol).

Evaluates ResNet-18 and ViT-S/32 with a linear (FC) and a 3-layer MLP head, plus
a pretrained [CLS] ViT-B/16, under the same bounding-box protocol as Table 1.

The ResNet-18 / ViT-S/32 weights are trained in a separate project; this script
only loads them. Point --sink-ckpt-dir at the directory containing::

    checkpoints_timm/baselines_mlp/model_99.pth   (keys: ema_base_r18, ema_base_r18_mlp)
    checkpoints/vits32_mlp_baselines/model_99.pth  (keys: ema_vits32, ema_vits32_mlp)

    python scripts/eval_nonlinear_heads.py --data-root /path/to/data \
        --sink-ckpt-dir /path/to/resnet_sink
"""

import argparse
import gc
import os
from pathlib import Path

import pandas as pd
import torch
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from revising_gap.data import ImageNetBBox, build_wnid_to_im1k_idx, imgnet_transform, masks_to_grids
from revising_gap.metrics import compute_batch_stats, compute_metrics, merge_stats
from revising_gap.models import MLPHead, ResNet18Patch, ViT_S32_Patch, ViTBasePatch16IN1K

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
NUM_WORKERS = 8
TOP_NS = [1, 5]
N_CLASSES = 1000


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing imagenet1k/ (or set DATA_ROOT)")
    ap.add_argument("--sink-ckpt-dir", type=Path, default=os.environ.get("SINK_CKPT_DIR"),
                    help="resnet_sink project root with the ResNet-18/ViT-S32 checkpoints")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    if args.data_root is None:
        ap.error("--data-root is required (or set the DATA_ROOT environment variable)")
    if args.sink_ckpt_dir is None:
        ap.error("--sink-ckpt-dir is required (or set the SINK_CKPT_DIR environment variable)")
    return args


def _load(model, state):
    state = dict(state)
    state.pop("n_averaged", None)
    consume_prefix_in_state_dict_if_present(state, "module.")
    model.load_state_dict(state)
    return model


def build_models(sink_dir: Path):
    """Yield (name, model, forward_fn) where forward_fn -> (spatial_logits, img_logits)."""
    r18_ckpt = sink_dir / "checkpoints_timm/baselines_mlp/model_99.pth"
    vit_ckpt = sink_dir / "checkpoints/vits32_mlp_baselines/model_99.pth"
    for p in (r18_ckpt, vit_ckpt):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing checkpoint {p}. Point --sink-ckpt-dir at the resnet_sink project root."
            )

    rc = torch.load(r18_ckpt, map_location="cpu", weights_only=False)
    resnet_fc = _load(ResNet18Patch(N_CLASSES), rc["ema_base_r18"])
    resnet_mlp = _load(
        ResNet18Patch(N_CLASSES, head=MLPHead(ResNet18Patch.feat_dim, N_CLASSES)),
        rc["ema_base_r18_mlp"],
    )

    vc = torch.load(vit_ckpt, map_location="cpu", weights_only=False)
    vit_fc = _load(ViT_S32_Patch(N_CLASSES), vc["ema_vits32"])
    vit_mlp = _load(
        ViT_S32_Patch(N_CLASSES, head=MLPHead(ViT_S32_Patch.feat_dim, N_CLASSES)),
        vc["ema_vits32_mlp"],
    )

    models = []
    # ResNet18Patch/ViT_S32_Patch.forward -> spatial (B,H,W,K); image logits = timm forward.
    for name, m in [("ResNet-18 FC", resnet_fc), ("ResNet-18 MLP", resnet_mlp),
                    ("ViT-S/32 FC", vit_fc), ("ViT-S/32 MLP", vit_mlp)]:
        models.append((name, m, lambda imgs, m=m: (m(imgs), m.model(imgs))))

    # Pretrained [CLS] ViT-B/16: forward -> (patch logits, patches, cls logits).
    vitb = ViTBasePatch16IN1K()
    models.append(("ViT-B/16 [CLS]", vitb, lambda imgs, m=vitb: (m(imgs)[0], m(imgs)[2])))
    return models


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

    agg_rows = []
    for name, model, forward_fn in build_models(args.sink_ckpt_dir):
        model = model.eval().to(DEVICE)
        grid_size = model.grid_size

        stats = {}
        for images, labels, masks in tqdm(loader, desc=f"Evaluating {name}"):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)
            fg_grid, blocky = masks_to_grids(masks, grid_size, margin_px=3)

            with torch.inference_mode():
                full_logits, img_lvl = forward_fn(images)
                fg_logits, _ = forward_fn(images * blocky)
                bg_logits, _ = forward_fn(images * ~blocky)

            batch_stats = compute_batch_stats(
                full_logits, fg_logits, bg_logits, fg_grid, labels, TOP_NS,
                img_lvl_logits=img_lvl,
            )
            stats = merge_stats(stats, batch_stats)

        m = compute_metrics(stats)
        agg_rows.append({"model": name, **{f"{k}_top1": v for k, v in m["top1"].items()}})
        model.cpu()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(agg_rows).set_index("model")
    df.to_csv(out_dir / "nonlinear_heads.csv")
    table = pd.DataFrame({
        "Top-1 Acc.": df["img_acc_top1"], "FG Det.": df["fg_hit_top1"], "Loc.": df["loc_top1"],
        "BG Act.": df["bg_hit_top1"], "BG Act. (w/o FG)": df["bg_hit_nofg_top1"],
        "ReaL Rec.": df["real_spatial_acc_top1"],
    }) * 100
    print("\nAppendix — nonlinear-head / [CLS] controls (%)\n")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
