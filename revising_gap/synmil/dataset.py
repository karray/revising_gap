"""Dataset for the synthetic multi-object scenes.

Returns the raw [0,1] image (no normalization) and the sampled single-label
``target``. With ``include_masks=True`` it also returns the semantic mask used
for the dense localization metric (0=background, class_id+1 otherwise). All
tensors are fixed-size, so the default collate works.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class SynMILDataset(Dataset):
    def __init__(self, root, split="train", include_masks=False):
        self.root = Path(root)
        self.include_masks = include_masks
        with (self.root / f"annotations_{split}.json").open() as f:
            payload = json.load(f)
        self.samples = payload["samples"]
        self.num_classes = int(payload["num_classes"])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        image = Image.open(self.root / rec["image"]).convert("RGB")
        item = {"image": to_tensor(image), "target": torch.tensor(rec["target"], dtype=torch.long)}
        if self.include_masks:
            semantic = Image.open(self.root / rec["semantic_mask"]).convert("L")
            item["semantic_mask"] = torch.from_numpy(np.array(semantic, dtype=np.int64))
        return item
