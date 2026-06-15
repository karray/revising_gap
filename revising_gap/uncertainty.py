"""Confidence and foreground-prototype scores for the thresholding ablation.

Each score assigns a scalar to every grid cell; cells below threshold tau are
dropped before recomputing Loc. and BG Act. The paper reports max-softmax,
normalized-entropy confidence, and cosine similarity to a foreground prototype
in logit space (``logit_fg``) and feature space (``feat_fg``). Prototypes are
the L2-normalized mean of correctly predicted *foreground* cells per class.
"""

import math

import torch
import torch.nn.functional as F


# ─────────────────────────────── confidence scores ───────────────────────────────


def max_softmax(logits):
    """Maximum softmax probability per cell. logits: [..., C] -> [...]."""
    return logits.softmax(dim=-1).max(dim=-1).values


def entropy_normalized(logits):
    """Normalized-entropy confidence 1 - H(p)/log K per cell."""
    p = logits.softmax(dim=-1)
    ent = -(p * p.clamp(min=1e-8).log()).sum(dim=-1)
    return 1.0 - ent / math.log(logits.shape[-1])


def sim_uncertainty(x, logits, prototypes):
    """Cosine similarity between each (normalized) ``x`` and its predicted-class prototype.

    ``x`` is logits or features [N, D]; ``prototypes`` is [C, D] pre-normalized.
    """
    preds = logits.argmax(dim=-1)
    x_norm = F.normalize(x, dim=-1)
    return (x_norm * prototypes[preds]).sum(dim=-1)


# ─────────────────────────────── prototype estimation ───────────────────────────────


def accumulate_prototypes(logits, features, labels, grid=None):
    """Accumulate per-class sums over correctly predicted cells.

    logits/features: [B, G, G, C]/[B, G, G, D]; labels: [B]; grid: [B, G, G] bool
    restricting which cells contribute (pass the foreground grid for ``*_fg``).
    """
    B, G, _, C = logits.shape
    D = features.shape[-1]

    preds = logits.argmax(dim=-1)
    correct = preds == labels.view(B, 1, 1)
    if grid is not None:
        correct = correct & grid

    flat_logits = logits.reshape(-1, C)
    flat_features = features.reshape(-1, D)
    flat_labels = labels.view(B, 1, 1).expand(B, G, G).reshape(-1)
    flat_correct = correct.reshape(-1)

    valid_logits = flat_logits[flat_correct]
    valid_features = flat_features[flat_correct]
    valid_labels = flat_labels[flat_correct]

    logit_sum = torch.zeros(C, C, device=logits.device, dtype=torch.float64)
    feat_sum = torch.zeros(C, D, device=logits.device, dtype=torch.float64)
    counts = torch.zeros(C, device=logits.device, dtype=torch.long)

    if valid_labels.numel() > 0:
        logit_sum.scatter_add_(0, valid_labels.unsqueeze(1).expand_as(valid_logits), valid_logits.double())
        feat_sum.scatter_add_(0, valid_labels.unsqueeze(1).expand_as(valid_features), valid_features.double())
        counts.scatter_add_(0, valid_labels, torch.ones_like(valid_labels))

    return {"logit_sum": logit_sum, "feat_sum": feat_sum, "counts": counts}


def merge_accumulators(a, b):
    return {k: a[k] + b[k] for k in ("logit_sum", "feat_sum", "counts")}


def finalize_prototypes(acc):
    """Normalize accumulated sums into unit-length (logit_fg, feat_fg) prototypes."""
    mask = acc["counts"] > 0
    logit_protos = torch.zeros_like(acc["logit_sum"], dtype=torch.float32)
    feat_protos = torch.zeros_like(acc["feat_sum"], dtype=torch.float32)
    logit_protos[mask] = F.normalize(acc["logit_sum"][mask].float(), dim=-1)
    feat_protos[mask] = F.normalize(acc["feat_sum"][mask].float(), dim=-1)
    return logit_protos, feat_protos
