"""Foreground/background localization statistics on dense class-score maps.

Counts are accumulated per class so both aggregate and per-class tables fall out
of the same pass. The mapping to paper columns::

    loc          Loc.            top-1 of full logits on foreground cells
    loc_nobg     Loc. (w/o BG)   top-1 of bg-occluded logits on foreground cells
    fg_hit       FG Det.         target predicted in >=1 foreground cell
    bg_hit       BG Act.         target predicted in >=1 background cell
    bg_hit_nofg  BG Act. (w/o FG) same, on fg-occluded logits
    img_acc      Top-1/Top-5     image-level accuracy
    real_hit     ReaL Acc.       image-level top-k hits any ReaL label  (ImageNet only)
    real_spatial_acc  ReaL Rec.  fraction of ReaL labels predicted somewhere on grid

``img_lvl_logits`` and ``real_labels`` are optional: COCO and ImageNet-A pass
the former, only ImageNet passes the latter.
"""

STAT_KEYS = (
    "spatial_tp", "spatial_fn", "spatial_nobg_tp", "spatial_nobg_fn",
    "fg_hit", "bg_hit", "bg_hit_nofg", "fg_total", "bg_total",
    "img_acc_hit", "img_acc_total",
    "real_acc_hit", "real_spatial_hit", "real_hit_total",
    "real_spatial_acc", "real_spatial_acc_total",
)


def _safe_div(num, den):
    return num / den if den > 0 else 0.0


def _empty_stats():
    return {k: 0 for k in STAT_KEYS}


def compute_ratios(s):
    """Raw counts -> ratio metrics (always returns every key)."""
    loc_total = s["spatial_tp"] + s["spatial_fn"]
    loc_nobg_total = s["spatial_nobg_tp"] + s["spatial_nobg_fn"]
    return {
        "loc": _safe_div(s["spatial_tp"], loc_total),
        "loc_nobg": _safe_div(s["spatial_nobg_tp"], loc_nobg_total),
        "fg_hit": _safe_div(s["fg_hit"], s["fg_total"]),
        "bg_hit": _safe_div(s["bg_hit"], s["bg_total"]),
        "bg_hit_nofg": _safe_div(s["bg_hit_nofg"], s["bg_total"]),
        "img_acc": _safe_div(s["img_acc_hit"], s["img_acc_total"]),
        "real_hit": _safe_div(s["real_acc_hit"], s["real_hit_total"]),
        "real_spatial_hit": _safe_div(s["real_spatial_hit"], s["real_hit_total"]),
        "real_spatial_acc": _safe_div(s["real_spatial_acc"], s["real_spatial_acc_total"]),
    }


def compute_batch_stats(
    full_logits, fg_logits, bg_logits, fg_grid, labels, top_ns,
    img_lvl_logits=None, real_labels=None,
):
    """Per-class stats for a batch.

    Args:
        full_logits/fg_logits/bg_logits: [B, G, G, C] dense logits for the
            unmodified, background-occluded, and foreground-occluded inputs.
        fg_grid:        [B, G, G] bool foreground mask.
        labels:         [B] int class labels (the evaluation class).
        top_ns:         list of K for top-K evaluation.
        img_lvl_logits: [B, C] image-level logits (optional).
        real_labels:    list (len B) of lists of ReaL label ids (optional).

    Returns: {n: {class: stats}}.
    """
    B = full_logits.shape[0]
    bg_grid = ~fg_grid
    labels_k = labels.view(B, 1, 1, 1)
    has_fg = fg_grid.any(dim=-1).any(dim=-1)
    has_bg = bg_grid.any(dim=-1).any(dim=-1)

    out = {}
    for n in top_ns:
        full_preds = full_logits.topk(n, dim=-1).indices
        full_correct = full_preds.eq(labels_k).any(dim=-1)
        fg_correct = fg_logits.topk(n, dim=-1).indices.eq(labels_k).any(dim=-1)
        bg_correct = bg_logits.topk(n, dim=-1).indices.eq(labels_k).any(dim=-1)

        spatial_tp = (full_correct & fg_grid).sum(dim=(-1, -2))
        spatial_fn = (~full_correct & fg_grid).sum(dim=(-1, -2))
        spatial_nobg_tp = (fg_correct & fg_grid).sum(dim=(-1, -2))
        spatial_nobg_fn = (~fg_correct & fg_grid).sum(dim=(-1, -2))

        full_fg_hit = (full_correct & fg_grid).any(dim=-1).any(dim=-1) & has_fg
        full_bg_hit = (full_correct & bg_grid).any(dim=-1).any(dim=-1) & has_bg
        bg_bg_hit = (bg_correct & bg_grid).any(dim=-1).any(dim=-1) & has_bg

        if img_lvl_logits is not None:
            img_topk = img_lvl_logits.topk(n, dim=-1).indices

        class_stats = {}
        for c_tensor in labels.unique():
            c = c_tensor.item()
            mask = labels == c_tensor
            mask_fg = mask & has_fg
            mask_bg = mask & has_bg

            s = _empty_stats()
            s["spatial_tp"] = spatial_tp[mask].sum().item()
            s["spatial_fn"] = spatial_fn[mask].sum().item()
            s["spatial_nobg_tp"] = spatial_nobg_tp[mask].sum().item()
            s["spatial_nobg_fn"] = spatial_nobg_fn[mask].sum().item()
            s["fg_hit"] = full_fg_hit[mask_fg].sum().item()
            s["bg_hit"] = full_bg_hit[mask_bg].sum().item()
            s["bg_hit_nofg"] = bg_bg_hit[mask_bg].sum().item()
            s["fg_total"] = mask_fg.sum().item()
            s["bg_total"] = mask_bg.sum().item()

            if img_lvl_logits is not None:
                s["img_acc_total"] = mask.sum().item()
                s["img_acc_hit"] = img_topk[mask].eq(c_tensor).any(dim=-1).sum().item()

                if real_labels is not None:
                    for b in mask.nonzero(as_tuple=False).view(-1).tolist():
                        if not real_labels[b]:
                            continue
                        real_set = set(real_labels[b])
                        spatial_preds = set(full_preds[b].reshape(-1).tolist())
                        s["real_hit_total"] += 1
                        if any(p in real_set for p in img_topk[b].tolist()):
                            s["real_acc_hit"] += 1
                        if spatial_preds & real_set:
                            s["real_spatial_hit"] += 1
                        s["real_spatial_acc"] += len(spatial_preds & real_set)
                        s["real_spatial_acc_total"] += len(real_set)

            class_stats[c] = s
        out[n] = class_stats
    return out


def merge_stats(a, b):
    """Sum two stats dicts per class (for accumulating across batches)."""
    merged = {}
    for n in set(a) | set(b):
        merged[n] = {}
        for c in set(a.get(n, {})) | set(b.get(n, {})):
            sa = a.get(n, {}).get(c)
            sb = b.get(n, {}).get(c)
            if sa is None:
                merged[n][c] = sb.copy()
            elif sb is None:
                merged[n][c] = sa.copy()
            else:
                merged[n][c] = {k: sa[k] + sb[k] for k in STAT_KEYS}
    return merged


def compute_metrics(total_stats):
    """Accumulated counts -> {"top1": ratios, "top1_per_class": {c: ratios}, ...}."""
    results = {}
    for n, class_stats in total_stats.items():
        if not class_stats:
            continue
        agg = _empty_stats()
        for s in class_stats.values():
            for k in STAT_KEYS:
                agg[k] += s[k]
        results[f"top{n}"] = compute_ratios(agg)
        results[f"top{n}_per_class"] = {c: compute_ratios(s) for c, s in class_stats.items()}
    return results
