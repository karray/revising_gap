"""Frozen-backbone feature extraction and linear-head training (COCO Table 3).

The backbone is frozen and head training uses no augmentation, so forwarding the
backbone once and reusing the GAP-pooled features across all linear epochs is
identical to end-to-end training, only far cheaper. ``extract_gap_features``
caches those features to disk automatically; delete the cache to recompute.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


@torch.inference_mode()
def extract_gap_features(backbone, dataset, device, batch_size=64, num_workers=8, cache_path=None):
    """Forward a frozen backbone over ``dataset`` and GAP-pool -> [N, feat_dim].

    ``dataset`` yields ``(image, _)``. If ``cache_path`` exists it is loaded;
    otherwise features are computed and saved there.
    """
    if cache_path is not None and Path(cache_path).exists():
        return torch.from_numpy(np.load(cache_path)).float()

    use_cuda = device.type == "cuda" and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16

    backbone = backbone.to(device).eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=use_cuda, persistent_workers=num_workers > 0,
    )

    chunks = []
    for images, _ in tqdm(loader, desc="extracting GAP features"):
        images = images.to(device, non_blocking=use_cuda)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=use_cuda):
            feats = backbone(images)              # [B, C, H, W]
        gap = feats.float().mean(dim=(2, 3))      # [B, C]
        chunks.append(gap.cpu())

    backbone.cpu()
    if use_cuda:
        torch.cuda.empty_cache()

    feats = torch.cat(chunks).float()
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, feats.numpy())
    return feats


def train_gap_head(
    head, train_feat, train_multi_hot, val_feat, val_multi_hot, val_labels,
    device=torch.device("cuda"), epochs=500, lr=1e-3, weight_decay=1e-4,
    batch_size=2048, label_smoothing=0.1,
):
    """Train the linear classifier (``head.get_classifier()``) on GAP features.

    Single-positive supervision: each step samples one present class per image
    from its multi-hot label. Returns ``(head, history)``; ``head.state_dict()``
    holds only the ``clf.*`` weights, loadable into an eval-time GAPHead.
    """
    head = head.to(device)
    clf = head.get_classifier()
    optimizer = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    tf = train_feat.to(device)
    tmh = train_multi_hot.to(device)
    vf = val_feat.to(device)
    vmh = val_multi_hot.to(device)
    vl = val_labels.to(device)
    n = tf.size(0)

    history = []
    for epoch in tqdm(range(epochs), desc="training head"):
        clf.train()
        train_correct = torch.tensor(0, device=device)
        train_loss_sum = torch.tensor(0.0, device=device)

        idx = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            b = idx[start:start + batch_size]
            feat, mhot = tf[b], tmh[b]
            labels = torch.multinomial(mhot, num_samples=1).squeeze(1)

            logits = clf(feat)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.detach() * feat.size(0)
            train_correct += (logits.detach().argmax(1) == labels).sum()
        scheduler.step()

        clf.eval()
        with torch.inference_mode():
            val_logits = clf(vf)
            val_loss = criterion(val_logits, vl)
            preds = val_logits.argmax(1)
            val_correct = (preds == vl).sum()
            val_any = vmh.gather(1, preds.unsqueeze(1)).squeeze(1).sum()

        history.append({
            "epoch": epoch,
            "train_loss": (train_loss_sum / n).item(),
            "train_acc": (train_correct / n).item(),
            "val_loss": val_loss.item(),
            "val_cls_acc": (val_correct / vf.size(0)).item(),
            "val_any_acc": (val_any / vf.size(0)).item(),
        })

    return head.cpu(), history
