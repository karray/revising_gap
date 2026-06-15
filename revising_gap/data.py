"""ImageNet bounding-box dataset and the shared image/mask transforms.

All inputs are 224x224: resize shorter side to 256, center-crop, ImageNet
normalization. Masks use the same geometry with nearest-neighbor interpolation.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2


# ─────────────────────────────── transforms ───────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Used for ImageNet bbox eval (transforms image *and* bounding boxes together).
imgnet_transform = v2.Compose(
    [
        v2.Resize(256),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

# Plain image transform (COCO, ImageNet-A folders).
img_transform = v2.Compose(
    [
        v2.Resize(256),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


# ───────────────────────────── wnid label mapping ─────────────────────────────


def build_wnid_to_im1k_idx(loc_synset_mapping_txt: str | Path) -> dict[str, int]:
    """wnid -> ImageNet-1K class index (0..999), in LOC_synset_mapping order."""
    wnids = []
    with Path(loc_synset_mapping_txt).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                wnids.append(line.split()[0])
    if len(wnids) != 1000:
        raise ValueError(f"Expected 1000 wnids, got {len(wnids)}")
    return {wnid: i for i, wnid in enumerate(wnids)}


# ──────────────────────────── mask -> grid helper ────────────────────────────


def masks_to_grids(masks, grid_size, margin_px=0, min_occupy=0.0):
    """[B, H, W] bool -> ([B, G, G] fg grid, [B, 1, H, W] blocky pixel mask).

    ``adaptive_avg_pool2d`` gives each cell's occupancy fraction (exact when the
    side length is divisible by ``grid_size``). A cell is foreground if that
    fraction exceeds ``min_occupy`` (``min_occupy=0`` → any pixel; the ImageNet
    bbox protocol. COCO uses ``min_occupy=0.5``). ``margin_px`` optionally dilates
    the pixel mask first so cells straddling an edge count.
    """
    B, H, W = masks.shape
    m = masks
    if margin_px > 0:
        kernel = 2 * margin_px + 1
        m = F.max_pool2d(
            m.unsqueeze(1).float(), kernel_size=kernel, stride=1, padding=margin_px
        ).squeeze(1).bool()
    grid = F.adaptive_avg_pool2d(m.unsqueeze(1).float(), (grid_size, grid_size))
    fg_grid = (grid >= min_occupy if min_occupy > 0 else grid > 0).squeeze(1)
    blocky_mask = F.interpolate(
        fg_grid.unsqueeze(1).float(), size=(H, W), mode="nearest"
    ).bool()
    return fg_grid, blocky_mask


# ───────────────────────────── ImageNet bbox dataset ─────────────────────────────


class ImageNetBBox(Dataset):
    """ImageNet validation images with ILSVRC localization boxes.

    Returns ``(image[3,224,224], label, mask[224,224] bool)`` where ``mask`` is the
    union of (transformed) bounding boxes for the image's single synset.
    """

    def __init__(self, img_dir, annotation_dir, wnid_to_idx, transform=None):
        self.img_dir = Path(img_dir)
        self.annotation_dir = Path(annotation_dir)
        self.wnid_to_idx = wnid_to_idx
        self.transform = transform
        self.images = sorted(self.img_dir.rglob("*.JPEG"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")

        xml_path = self.annotation_dir / f"{img_path.stem}.xml"
        boxes, wnid = self._parse_annotation(xml_path)
        label = self.wnid_to_idx[wnid]

        if self.transform:
            boxes = tv_tensors.BoundingBoxes(
                boxes, format="XYXY", canvas_size=image.size[::-1]
            )
            image, boxes = self.transform(image, boxes)

        mask = torch.zeros(image.shape[1:], dtype=torch.bool)
        for box in boxes.int():
            xmin, ymin, xmax, ymax = box
            mask[ymin:ymax, xmin:xmax] = True

        return image, label, mask

    @staticmethod
    def _parse_annotation(xml_path):
        root = ET.parse(xml_path).getroot()
        boxes = []
        wnid = None
        for obj in root.findall("object"):
            wnid = obj.find("name").text.strip()
            b = obj.find("bndbox")
            boxes.append(
                [int(float(b.find(t).text)) for t in ("xmin", "ymin", "xmax", "ymax")]
            )
        return boxes, wnid
