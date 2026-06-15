"""MS-COCO datasets and one-time annotation preprocessing.

Two passes over the COCO instance annotations:
  * ``build_annotation_index`` filters annotations whose mask occupies < 1% of
    the 224x224 crop, keeps images with >=1 surviving annotation, and writes a
    compact per-image JSON index plus a category map.
  * ``precompute_multi_hot`` caches the [N, K] multi-hot label matrix.

Datasets:
  * ``CocoMultiLabelDataset`` -> (image, multi_hot)        (head training)
  * ``CocoMaskDataset``       -> {image, label, mask}      (one per annotation; eval)
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as coco_mask
from torch.utils.data import Dataset
from torchvision.transforms import Compose
from tqdm.auto import tqdm

from .data import img_transform


# ──────────────────────────── mask transforms ────────────────────────────


class ResizeNearestMask:
    """Resize shorter side to ``size`` with nearest-neighbor interpolation."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        if not isinstance(mask, torch.Tensor):
            mask = torch.as_tensor(mask).float()
        h, w = mask.shape
        if h < w:
            new_h, new_w = self.size, int(round(w * self.size / h))
        else:
            new_h, new_w = int(round(h * self.size / w)), self.size
        return F.interpolate(mask[None, None], size=(new_h, new_w), mode="nearest")[0, 0]


class CenterCropMask:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, mask: torch.Tensor) -> torch.Tensor:
        h, w = mask.shape
        top = (h - self.size) // 2
        left = (w - self.size) // 2
        return mask[top:top + self.size, left:left + self.size].contiguous()


# Compose (not a lambda) so the dataset stays picklable for multi-worker DataLoaders.
mask_transform = Compose([ResizeNearestMask(256), CenterCropMask(224)])


# ──────────────────────────── annotation preprocessing ────────────────────────────


def seg_to_mask(segmentation, img_h: int, img_w: int) -> np.ndarray:
    if isinstance(segmentation, dict):
        if isinstance(segmentation["counts"], list):
            rle = coco_mask.frPyObjects(segmentation, img_h, img_w)
        else:
            rle = segmentation
    else:
        rle = coco_mask.frPyObjects(segmentation, img_h, img_w)
        rle = coco_mask.merge(rle)
    return coco_mask.decode(rle)


def build_annotation_index(
    annotation_path, output_path, mask_transform=mask_transform,
    mask_size: int = 224, min_fill: float = 0.01,
):
    """Filter annotations by visible area and write a per-image JSON index."""
    with open(annotation_path) as f:
        data = json.load(f)

    output_path = Path(output_path)
    json_path = output_path / "jsons"
    json_path.mkdir(parents=True, exist_ok=True)

    min_pixels = min_fill * mask_size**2
    id_to_img = {img["id"]: img for img in data["images"]}

    category_ids = set()
    annotation_per_image = {}
    for ann in tqdm(data["annotations"], desc="filtering annotations"):
        img_info = id_to_img[ann["image_id"]]
        mask = seg_to_mask(ann["segmentation"], img_info["height"], img_info["width"])
        mask_tensor = torch.from_numpy(mask.astype(np.float32))
        if mask_transform is not None:
            mask_tensor = mask_transform(mask_tensor)
        if mask_tensor.sum() >= min_pixels:
            annotation_per_image.setdefault(ann["image_id"], []).append(ann)
            category_ids.add(ann["category_id"])

    ids_with_annotations = set(annotation_per_image.keys())
    id_to_img_kept = {i: id_to_img[i] for i in ids_with_annotations}
    with open(output_path / "id_to_img.json", "w") as f:
        json.dump(id_to_img_kept, f)

    cats = sorted(category_ids)
    coco_cat_names = {c["id"]: c["name"] for c in data["categories"]}
    cat_id_to_idx, idx_to_cat_id, cat_names = {}, {}, []
    for i, cat in enumerate(cats):
        cat_id_to_idx[cat] = i
        idx_to_cat_id[i] = cat
        cat_names.append(coco_cat_names[cat])

    with open(output_path / "categories.json", "w") as f:
        json.dump(
            {"cat_id_to_idx": cat_id_to_idx, "idx_to_cat_id": idx_to_cat_id, "cat_names": cat_names},
            f,
        )

    for img_id, anns in tqdm(annotation_per_image.items(), desc="writing index"):
        with open(json_path / f"{img_id}.json", "w") as f:
            json.dump(anns, f)


def build_mask_index(annotation_dir, cat_id_to_idx) -> list[dict]:
    """One entry per (image, class): {img_id, ann_indices, cat_idx}."""
    json_dir = Path(annotation_dir)
    grouped = {}
    for json_file in sorted(json_dir.glob("*.json")):
        img_id = json_file.stem
        with open(json_file) as f:
            anns = json.load(f)
        for ann_idx, ann in enumerate(anns):
            cat_id = str(ann["category_id"])
            if cat_id in cat_id_to_idx:
                grouped.setdefault((img_id, cat_id_to_idx[cat_id]), []).append(ann_idx)
    return [
        {"img_id": img_id, "ann_indices": indices, "cat_idx": cat_idx}
        for (img_id, cat_idx), indices in sorted(grouped.items())
    ]


# ──────────────────────────────── datasets ────────────────────────────────


class CocoBase(Dataset):
    """Shared image loading and category/id maps."""

    def __init__(self, img_dir, annotation_dir, transform=img_transform, category_path=None):
        self.img_dir = Path(img_dir)
        self.transform = transform

        annotation_dir = Path(annotation_dir)
        self.json_dir = annotation_dir / "jsons"

        if category_path is None:
            category_path = annotation_dir / "categories.json"
        with open(category_path) as f:
            categories = json.load(f)
        self.cat_id_to_idx = categories["cat_id_to_idx"]
        self.idx_to_cat_id = categories["idx_to_cat_id"]
        self.cat_names = categories["cat_names"]
        self.n_classes = len(self.cat_id_to_idx)

        with open(annotation_dir / "id_to_img.json") as f:
            self.id_to_img = json.load(f)

    def _load_image(self, img_info):
        img = Image.open(self.img_dir / img_info["file_name"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

    def _load_annotations(self, img_id):
        with open(self.json_dir / f"{img_id}.json") as f:
            return json.load(f)


class CocoMultiLabelDataset(CocoBase):
    """Returns (image, multi_hot[n_classes])."""

    def __init__(self, img_dir, annotation_dir, transform=img_transform, category_path=None):
        super().__init__(img_dir, annotation_dir, transform, category_path)
        self.image_ids = sorted(self.id_to_img.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        cat_indices = [
            self.cat_id_to_idx[str(c["category_id"])]
            for c in self._load_annotations(img_id)
        ]
        multi_hot = torch.zeros(self.n_classes, dtype=torch.float32)
        multi_hot[cat_indices] = 1.0
        return self._load_image(self.id_to_img[img_id]), multi_hot


class CocoMaskDataset(CocoBase):
    """One sample per (image, class): {"image", "label", "mask"}."""

    def __init__(self, img_dir, annotation_dir, transform=img_transform,
                 mask_transform=mask_transform, category_path=None):
        super().__init__(img_dir, annotation_dir, transform, category_path)
        self.mask_transform = mask_transform
        self.index = build_mask_index(self.json_dir, self.cat_id_to_idx)

    def __len__(self):
        return len(self.index)

    def _load_mask(self, entry):
        img_info = self.id_to_img[entry["img_id"]]
        h, w = img_info["height"], img_info["width"]
        anns = self._load_annotations(entry["img_id"])
        mask = np.zeros((h, w), dtype=np.float32)
        for ann_idx in entry["ann_indices"]:
            mask = np.maximum(mask, seg_to_mask(anns[ann_idx]["segmentation"], h, w))
        mask = torch.from_numpy(mask)
        if self.mask_transform is not None:
            mask = self.mask_transform(mask)
        return mask

    def __getitem__(self, idx):
        entry = self.index[idx]
        return {
            "image": self._load_image(self.id_to_img[entry["img_id"]]),
            "label": entry["cat_idx"],
            "mask": self._load_mask(entry),
        }


def precompute_multi_hot(dataset: CocoMultiLabelDataset, out_path):
    """Cache the [N, n_classes] multi-hot label matrix (image order)."""
    n = len(dataset)
    mhot = np.zeros((n, dataset.n_classes), dtype=np.float32)
    for i, img_id in tqdm(enumerate(dataset.image_ids), total=n, desc="multi-hot"):
        cats = [
            dataset.cat_id_to_idx[str(c["category_id"])]
            for c in dataset._load_annotations(img_id)
        ]
        mhot[i, cats] = 1.0
    np.save(out_path, mhot)
    return mhot
