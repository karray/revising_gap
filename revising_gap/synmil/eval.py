"""Evaluation metrics for the synthetic experiment.

  * ``image_acc`` -- image-level Top-1 against the sampled single-label target.
  * ``loc``       -- dense localization: over foreground grid cells (any object
                     present after any-pixel projection), the fraction whose
                     dense top-1 matches a class present in that cell.
"""

from __future__ import annotations

import torch
from tqdm.auto import tqdm


def mask_to_grid_presence(semantic_mask, grid_h, grid_w, num_classes):
    """[B, H, W] semantic mask -> [B, Gh, Gw, K] bool class presence (any pixel)."""
    B, H, W = semantic_mask.shape
    ch, cw = H // grid_h, W // grid_w
    cells = semantic_mask[:, :grid_h * ch, :grid_w * cw].view(B, grid_h, ch, grid_w, cw)
    presence = torch.zeros(B, grid_h, grid_w, num_classes, dtype=torch.bool)
    for c in range(num_classes):
        presence[..., c] = (cells == c + 1).any(dim=2).any(dim=3)
    return presence


@torch.no_grad()
def evaluate(model, loader, device, num_classes, desc="eval"):
    model.eval()
    img_correct = img_total = 0
    loc_correct = loc_total = 0
    for batch in tqdm(loader, desc=desc, leave=False):
        image = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        out = model(image)

        img_correct += (out["image_logits"].argmax(-1) == target).sum().item()
        img_total += target.numel()

        B, Gh, Gw, _ = out["patch_logits"].shape
        pred_grid = out["patch_logits"].argmax(-1).cpu()                 # [B, Gh, Gw]
        presence = mask_to_grid_presence(batch["semantic_mask"], Gh, Gw, num_classes)
        obj = presence.any(-1)                                           # foreground cells
        hit = presence.gather(-1, pred_grid.unsqueeze(-1)).squeeze(-1)   # pred present in cell?
        loc_correct += (hit & obj).sum().item()
        loc_total += obj.sum().item()

    return {"image_acc": img_correct / max(img_total, 1), "loc": loc_correct / max(loc_total, 1)}
