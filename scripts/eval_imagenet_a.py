"""Table 2: ImageNet-A image-level accuracy and spatial detection.

ImageNet-A has no boxes, so we report only image-level Top-1/Top-5 accuracy and
spatial detection (Det.: the target predicted in at least one grid cell).

    python scripts/eval_imagenet_a.py --data-root /path/to/data

Prints the Table 2 columns and writes <out>/imagenet/imagenet_a.csv.
"""

import argparse
import gc
import os
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm.auto import tqdm

from revising_gap.data import build_wnid_to_im1k_idx, imgnet_transform
from revising_gap.models import IMAGENET_BASELINES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 8
TOP_NS = [1, 5]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                    help="dataset root containing imagenet1k/imagenet-a/ (or set DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=Path("results"))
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

    wnid_to_idx = build_wnid_to_im1k_idx(imagenet_root / "LOC_synset_mapping.txt")
    ds = ImageFolder(root=imagenet_root / "imagenet-a", transform=imgnet_transform)
    # ImageFolder labels are local wnid-sorted indices; remap to ImageNet-1K indices.
    remap = torch.tensor([wnid_to_idx[wnid] for wnid in ds.classes])
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=NUM_WORKERS > 0,
    )

    rows = []
    for name, build in IMAGENET_BASELINES:
        model = build().eval().to(DEVICE)
        stats = {n: {"correct": 0, "hit": 0, "total": 0} for n in TOP_NS}

        for images, label in tqdm(loader, desc=f"Evaluating {name}"):
            images = images.to(DEVICE, non_blocking=True)
            labels = remap[label].to(DEVICE, non_blocking=True)

            with torch.inference_mode():
                img_lvl_logits = model.model(images)
                spatial_logits, _, _ = model(images)

            for n in TOP_NS:
                img_topk = img_lvl_logits.topk(n, dim=-1).indices
                spatial_topk = spatial_logits.topk(n, dim=-1).indices
                spatial_topk = spatial_topk.view(spatial_topk.size(0), -1)
                stats[n]["correct"] += img_topk.eq(labels[:, None]).any(dim=-1).sum().item()
                stats[n]["hit"] += spatial_topk.eq(labels[:, None]).any(dim=-1).sum().item()
                stats[n]["total"] += labels.size(0)

        row = {"model": name}
        for n in TOP_NS:
            t = stats[n]
            row[f"top{n}_acc"] = t["correct"] / t["total"]
            row[f"top{n}_det"] = t["hit"] / t["total"]
        rows.append(row)

        model.cpu()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(out_dir / "imagenet_a.csv")

    table = pd.DataFrame({
        "Top-1 Acc": df["top1_acc"], "Top-1 Det.": df["top1_det"],
        "Top-5 Acc": df["top5_acc"], "Top-5 Det.": df["top5_det"],
    }) * 100
    print("\nTable 2 — ImageNet-A (%)\n")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
