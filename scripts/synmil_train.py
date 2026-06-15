"""Train a GAP classifier from scratch on the synthetic dataset.

Single image-level label per scene, cross-entropy on the mean-pooled logits.
The two architectures use the paper's recipes (hardcoded below); generate the
data first with scripts/synmil_generate.py.

    python scripts/synmil_train.py --data data/synmil --arch resnet18
    python scripts/synmil_train.py --data data/synmil --arch vits32

Each epoch reports image-level Top-1 and dense localization (Loc.) on val, and
saves best.pt (by val Top-1) and last.pt under <out>/<arch>/.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from revising_gap.synmil.dataset import SynMILDataset
from revising_gap.synmil.eval import evaluate
from revising_gap.synmil.models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Paper recipes (batch 512, up to 100 epochs, 5 warmup epochs, cosine decay).
RECIPES = {
    "resnet18": dict(opt="sgd", lr=0.15, weight_decay=1e-4, momentum=0.9, lr_min=0.0),
    "vits32":   dict(opt="adamw", lr=1.5e-3, weight_decay=0.05, lr_min=1e-5),
}
WARMUP_EPOCHS = 5
WARMUP_DECAY = 0.01


def lr_at_epoch(base_lr, lr_min, epoch, epochs):
    if epoch < WARMUP_EPOCHS:
        scale = WARMUP_DECAY + (1.0 - WARMUP_DECAY) * (epoch + 1) / WARMUP_EPOCHS
        return base_lr * scale
    progress = (epoch - WARMUP_EPOCHS) / max(1, epochs - WARMUP_EPOCHS)
    return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def build_optimizer(model, r):
    if r["opt"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=r["lr"], momentum=r["momentum"],
                               weight_decay=r["weight_decay"])
    return torch.optim.AdamW(model.parameters(), lr=r["lr"], weight_decay=r["weight_decay"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path, help="dataset root from synmil_generate.py")
    p.add_argument("--arch", required=True, choices=["resnet18", "vits32"])
    p.add_argument("--out", type=Path, default=Path("results/synmil"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    recipe = RECIPES[args.arch]

    train_ds = SynMILDataset(args.data, "train", include_masks=False)
    val_ds = SynMILDataset(args.data, "val", include_masks=True)
    num_classes = train_ds.num_classes

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin, persistent_workers=args.workers > 0)

    model = build_model(args.arch, num_classes).to(DEVICE)
    optimizer = build_optimizer(model, recipe)
    criterion = torch.nn.CrossEntropyLoss()
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = args.out / args.arch
    out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0

    for epoch in range(args.epochs):
        lr = lr_at_epoch(recipe["lr"], recipe["lr_min"], epoch, args.epochs)
        for g in optimizer.param_groups:
            g["lr"] = lr

        model.train()
        correct = total = 0
        for batch in tqdm(train_loader, desc=f"train e{epoch:03d}", leave=False):
            image = batch["image"].to(DEVICE, non_blocking=True)
            target = batch["target"].to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(image)
                loss = criterion(out["image_logits"], target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            correct += (out["image_logits"].argmax(-1) == target).sum().item()
            total += target.numel()

        val = evaluate(model, val_loader, DEVICE, num_classes, desc=f"val e{epoch:03d}")
        print(f"epoch {epoch:03d}  lr={lr:.5g}  train_acc={correct/total:.3f}  "
              f"val_top1={val['image_acc']:.3f}  val_loc={val['loc']:.3f}")

        ckpt = {"model": model.state_dict(), "epoch": epoch, "arch": args.arch, "val": val}
        torch.save(ckpt, out_dir / "last.pt")
        if val["image_acc"] > best_acc:
            best_acc = val["image_acc"]
            torch.save(ckpt, out_dir / "best.pt")

    print(f"\nbest val Top-1 = {best_acc:.3f}; checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
