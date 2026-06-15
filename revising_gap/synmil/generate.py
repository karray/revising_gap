"""Generate the synthetic multi-object dataset (geometric symbols).

Each scene renders 3-5 symbols sampled without replacement from 20 classes onto
a light background, and saves the RGB image, a semantic mask (0=background,
class_id+1 otherwise), an instance mask, and a per-image JSON record (sampled
target, visible class set, per-object boxes/centers/areas/colors/angles).

Class identity = a base shape (``class_id % 10``) crossed with a pattern
(``class_id // 10``: 0-9 center-dot, 10-19 diagonal-cross). Generation is
deterministic given ``--seed``.

    python scripts/synmil_generate.py --output data/synmil \
        --train 500000 --val 50000 --test 50000 --seed 0 --workers 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm.auto import tqdm


GEOMETRIC_SHAPE_NAMES = [
    "circle", "rounded square", "triangle", "diamond", "pentagon",
    "hexagon", "star", "cross", "crescent", "eight-point star",
]
GEOMETRIC_PATTERN_NAMES = ["center dot", "diagonal cross", "plus mark", "stripes"]

PALETTE = [
    (190, 57, 43), (47, 111, 196), (52, 145, 85), (204, 133, 34), (132, 82, 190),
    (50, 150, 164), (210, 76, 133), (102, 118, 42), (96, 86, 64), (45, 45, 45),
]


@dataclass(frozen=True)
class ObjectSpec:
    class_id: int
    instance_id: int
    size: int
    angle: float
    center: tuple[int, int]
    color: tuple[int, int, int]
    accent: tuple[int, int, int]


def _regular_polygon(cx, cy, r, n, phase=-math.pi / 2):
    return [
        (cx + r * math.cos(phase + 2 * math.pi * i / n), cy + r * math.sin(phase + 2 * math.pi * i / n))
        for i in range(n)
    ]


def _star_polygon(cx, cy, outer, inner, points=5):
    pts = []
    for i in range(points * 2):
        r = outer if i % 2 == 0 else inner
        phase = -math.pi / 2 + math.pi * i / points
        pts.append((cx + r * math.cos(phase), cy + r * math.sin(phase)))
    return pts


def geometric_symbol_name(class_id: int) -> str:
    shape = GEOMETRIC_SHAPE_NAMES[class_id % len(GEOMETRIC_SHAPE_NAMES)]
    pattern = GEOMETRIC_PATTERN_NAMES[min(class_id // len(GEOMETRIC_SHAPE_NAMES), len(GEOMETRIC_PATTERN_NAMES) - 1)]
    return f"{shape} + {pattern}"


def _draw_base_shape(draw, class_id, box, fill):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    r = min(w, h) / 2
    shape_id = class_id % 10
    if shape_id == 0:
        draw.ellipse(box, fill=fill)
    elif shape_id == 1:
        draw.rounded_rectangle(box, radius=max(2, int(r * 0.18)), fill=fill)
    elif shape_id == 2:
        draw.polygon(_regular_polygon(cx, cy, r, 3), fill=fill)
    elif shape_id == 3:
        draw.polygon(_regular_polygon(cx, cy, r, 4), fill=fill)
    elif shape_id == 4:
        draw.polygon(_regular_polygon(cx, cy, r, 5), fill=fill)
    elif shape_id == 5:
        draw.polygon(_regular_polygon(cx, cy, r, 6), fill=fill)
    elif shape_id == 6:
        draw.polygon(_star_polygon(cx, cy, r, r * 0.42, 5), fill=fill)
    elif shape_id == 7:
        arm = r * 0.36
        draw.polygon([
            (cx - arm, y0), (cx + arm, y0), (cx + arm, cy - arm),
            (x1, cy - arm), (x1, cy + arm), (cx + arm, cy + arm),
            (cx + arm, y1), (cx - arm, y1), (cx - arm, cy + arm),
            (x0, cy + arm), (x0, cy - arm), (cx - arm, cy - arm),
        ], fill=fill)
    elif shape_id == 8:
        draw.pieslice(box, start=35, end=325, fill=fill)
        cut = (int(x0 + w * 0.28), int(y0 + h * 0.16), int(x1 + w * 0.08), int(y1 - h * 0.16))
        draw.ellipse(cut, fill=0)
    else:
        draw.polygon(_star_polygon(cx, cy, r, r * 0.55, 8), fill=fill)


def _draw_pattern(pattern, mask, class_id, accent):
    draw = ImageDraw.Draw(pattern)
    w, h = pattern.size
    cx, cy = w // 2, h // 2
    p = class_id // 10
    if p == 0:
        draw.ellipse((cx - w // 9, cy - h // 9, cx + w // 9, cy + h // 9), fill=accent + (255,))
    elif p == 1:
        lw = max(3, w // 14)
        draw.line((w * 0.25, h * 0.25, w * 0.75, h * 0.75), fill=accent + (255,), width=lw)
        draw.line((w * 0.75, h * 0.25, w * 0.25, h * 0.75), fill=accent + (255,), width=lw)
    elif p == 2:
        lw = max(3, w // 14)
        draw.line((w * 0.2, cy, w * 0.8, cy), fill=accent + (255,), width=lw)
        draw.line((cx, h * 0.2, cx, h * 0.8), fill=accent + (255,), width=lw)
    else:
        lw = max(2, w // 18)
        for frac in (0.35, 0.5, 0.65):
            y = int(h * frac)
            draw.line((w * 0.22, y, w * 0.78, y), fill=accent + (255,), width=lw)
    pattern.putalpha(Image.composite(pattern.getchannel("A"), Image.new("L", pattern.size, 0), mask))


def _trim_to_mask_bbox(rgba, mask):
    bbox = mask.getbbox()
    if bbox is None:
        return rgba, mask
    return rgba.crop(bbox), mask.crop(bbox)


def _render_symbol(class_id, size, angle, color, accent):
    pad = max(8, size // 6)
    side = size + 2 * pad
    mask = Image.new("L", (side, side), 0)
    _draw_base_shape(ImageDraw.Draw(mask), class_id, (pad, pad, side - pad, side - pad), fill=255)

    rgba = Image.new("RGBA", (side, side), color + (0,))
    rgba.putalpha(mask)
    pattern = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    _draw_pattern(pattern, mask, class_id, accent)
    rgba.alpha_composite(pattern)

    rotated_rgba = rgba.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
    rotated_mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, expand=True)
    return _trim_to_mask_bbox(rotated_rgba, rotated_mask)


def _paste_symbol(image, semantic, instance, spec, rgba, mask, mask_area):
    w, h = mask.size
    x0 = int(spec.center[0] - w // 2)
    y0 = int(spec.center[1] - h // 2)
    image.alpha_composite(rgba, dest=(x0, y0))
    semantic.paste(Image.new("L", (w, h), spec.class_id + 1), (x0, y0), mask)
    instance.paste(Image.new("L", (w, h), spec.instance_id), (x0, y0), mask)
    return {
        "class_id": spec.class_id, "instance_id": spec.instance_id,
        "bbox": [x0, y0, x0 + w, y0 + h], "center": [spec.center[0], spec.center[1]],
        "size": spec.size, "angle": round(float(spec.angle), 4),
        "color": list(spec.color), "area": int(mask_area),
    }


def _sample_color(rng):
    base = rng.choice(PALETTE)
    return tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in base)


def _intersects(candidate_mask, candidate_area, loc, occupied, max_overlap):
    x0, y0 = loc
    h, w = candidate_mask.shape
    overlap = int((candidate_mask & occupied[y0:y0 + h, x0:x0 + w]).sum())
    return candidate_area == 0 or (overlap / candidate_area) > max_overlap


def render_scene(*, rng, image_size, class_ids, target, min_size, max_size, max_overlap):
    bg = tuple(rng.randint(220, 252) for _ in range(3))
    image = Image.new("RGBA", (image_size, image_size), bg + (255,))
    semantic = Image.new("L", (image_size, image_size), 0)
    instance = Image.new("L", (image_size, image_size), 0)
    occupied = np.zeros((image_size, image_size), dtype=bool)

    objects = []
    shuffled = list(class_ids)
    rng.shuffle(shuffled)
    for instance_id, class_id in enumerate(shuffled, start=1):
        size = rng.randint(min_size, max_size)
        angle = rng.uniform(-180, 180)
        color = _sample_color(rng)
        accent = (24, 24, 24) if sum(color) > 360 else (245, 245, 245)
        rgba, mask = _render_symbol(class_id, size, angle, color, accent)

        w, h = mask.size
        if w >= image_size or h >= image_size:
            raise ValueError(f"Rendered object {w}x{h} larger than canvas {image_size}.")
        mask_np = np.array(mask, dtype=np.uint8) > 0
        mask_area = int(mask_np.sum())

        loc = None
        for _ in range(250):
            x0 = rng.randint(0, image_size - w)
            y0 = rng.randint(0, image_size - h)
            if not _intersects(mask_np, mask_area, (x0, y0), occupied, max_overlap):
                loc = (x0, y0)
                break
        if loc is None:
            loc = (rng.randint(0, image_size - w), rng.randint(0, image_size - h))

        cx, cy = loc[0] + w // 2, loc[1] + h // 2
        spec = ObjectSpec(class_id, instance_id, size, angle, (cx, cy), color, accent)
        objects.append(_paste_symbol(image, semantic, instance, spec, rgba, mask, mask_area))
        occupied[loc[1]:loc[1] + h, loc[0]:loc[0] + w] |= mask_np

    record = {"target": target, "visible_classes": sorted(set(class_ids)), "objects": objects}
    return image.convert("RGB"), semantic, instance, record


def _choose_classes(rng, num_classes, min_objects, max_objects):
    n = rng.randint(min_objects, max_objects)
    classes = rng.sample(range(num_classes), n)
    return classes, rng.choice(classes)


def _sample_seed(seed, idx):
    """Mix split seed and sample index into a stable per-sample seed."""
    x = (seed + idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _generate_one(idx, *, root, split, seed, num_classes, min_objects, max_objects,
                  image_size, min_size, max_size, max_overlap, png_compress_level):
    rng = random.Random(_sample_seed(seed, idx))
    class_ids, target = _choose_classes(rng, num_classes, min_objects, max_objects)
    rgb, semantic, instance, record = render_scene(
        rng=rng, image_size=image_size, class_ids=class_ids, target=target,
        min_size=min_size, max_size=max_size, max_overlap=max_overlap,
    )
    stem = f"{idx:06d}.png"
    rels = {
        "image": f"images/{split}/{stem}",
        "semantic_mask": f"semantic_masks/{split}/{stem}",
        "instance_mask": f"instance_masks/{split}/{stem}",
    }
    for img, key in ((rgb, "image"), (semantic, "semantic_mask"), (instance, "instance_mask")):
        img.save(root / rels[key], compress_level=png_compress_level, optimize=False)
    record.update({"id": idx, **rels})
    return record


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def generate_split(*, root, split, count, seed, num_classes, min_objects, max_objects,
                   image_size, min_size, max_size, max_overlap, png_compress_level,
                   workers=1, chunksize=16):
    for sub in ("images", "semantic_masks", "instance_masks"):
        (root / sub / split).mkdir(parents=True, exist_ok=True)

    make = partial(
        _generate_one, root=root, split=split, seed=seed, num_classes=num_classes,
        min_objects=min_objects, max_objects=max_objects, image_size=image_size,
        min_size=min_size, max_size=max_size, max_overlap=max_overlap,
        png_compress_level=png_compress_level,
    )
    if workers <= 1:
        samples = [make(i) for i in tqdm(range(count), desc=f"generate {split}", file=sys.stdout)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            samples = list(tqdm(ex.map(make, range(count), chunksize=chunksize),
                                total=count, desc=f"generate {split}", file=sys.stdout))
    return {"split": split, "seed": seed, "num_classes": num_classes,
            "image_size": image_size, "samples": samples}


def generate_dataset(args):
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    class_names = [f"symbol_{i:02d}" for i in range(args.num_classes)]
    split_counts = {"train": args.train, "val": args.val, "test": args.test}
    split_offsets = {"train": 0, "val": 10_000_000, "test": 20_000_000}

    _write_json(root / "metadata.json", {
        "num_classes": args.num_classes, "classes": class_names,
        "symbol_specs": [{"class_id": i, "geometric_symbol": geometric_symbol_name(i)}
                         for i in range(args.num_classes)],
        "image_size": args.image_size, "min_objects": args.min_objects,
        "max_objects": args.max_objects, "min_size": args.min_size, "max_size": args.max_size,
        "max_overlap": args.max_overlap,
        "semantic_mask": "0=background, class_id+1 otherwise",
        "instance_mask": "0=background, per-image instance_id otherwise",
    })

    for split, count in split_counts.items():
        payload = generate_split(
            root=root, split=split, count=count, seed=args.seed + split_offsets[split],
            num_classes=args.num_classes, min_objects=args.min_objects, max_objects=args.max_objects,
            image_size=args.image_size, min_size=args.min_size, max_size=args.max_size,
            max_overlap=args.max_overlap, png_compress_level=args.png_compress_level,
            workers=args.workers, chunksize=args.chunksize,
        )
        payload["classes"] = class_names
        _write_json(root / f"annotations_{split}.json", payload)
        print(f"{split}: wrote {count} samples to {root}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Generate the synthetic multi-object dataset")
    p.add_argument("--output", default="data/synmil")
    p.add_argument("--train", type=int, default=500_000)
    p.add_argument("--val", type=int, default=50_000)
    p.add_argument("--test", type=int, default=50_000)
    p.add_argument("--num-classes", type=int, default=20)
    p.add_argument("--min-objects", type=int, default=3)
    p.add_argument("--max-objects", type=int, default=5)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--min-size", type=int, default=42)
    p.add_argument("--max-size", type=int, default=68)
    p.add_argument("--max-overlap", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--png-compress-level", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunksize", type=int, default=16)
    return p.parse_args(argv)


def main(argv=None):
    generate_dataset(parse_args(argv))


if __name__ == "__main__":
    main()
