"""Dense-readout classifiers trained from scratch on the synthetic dataset.

Both models apply a linear classifier at every spatial location to get a
``(B, H, W, K)`` dense readout; the image-level logits used for the training
loss are the spatial mean (GAP). ViT-S/32 uses no class token and average
pooling, matching the paper's recipe.
"""

from __future__ import annotations

import timm
import torch
from torch import nn
from torchvision.models import resnet18


def _classify_grid(feat, classifier):
    """[B, C, H, W] features -> [B, H, W, K] per-cell logits."""
    B, C, H, W = feat.shape
    flat = feat.permute(0, 2, 3, 1).reshape(B * H * W, C)
    return classifier(flat).view(B, H, W, -1)


class ResNet18MIL(nn.Module):
    """ResNet-18 with the classifier applied before global average pooling."""

    def __init__(self, num_classes: int):
        super().__init__()
        base = resnet18(weights=None)
        self.features = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4,
        )
        self.classifier = nn.Linear(base.fc.in_features, num_classes)

    def forward(self, x):
        patch_logits = _classify_grid(self.features(x), self.classifier)
        image_logits = patch_logits.mean(dim=(1, 2))
        return {"patch_logits": patch_logits, "image_logits": image_logits}


class TimmViTMIL(nn.Module):
    """timm ViT-Small/32, no class token, classifier applied per patch token."""

    def __init__(self, num_classes: int, model_name="vit_small_patch32_224"):
        super().__init__()
        self.model = timm.create_model(
            model_name, pretrained=False, num_classes=num_classes,
            class_token=False, global_pool="avg", drop_rate=0.0, drop_path_rate=0.0,
        )
        gh, gw = self.model.patch_embed.grid_size
        self.grid_h, self.grid_w = int(gh), int(gw)

    def forward(self, x):
        feat = self.model.forward_features(x)            # [B, T, C]
        B, T, C = feat.shape
        flat = self.model.head_drop(self.model.fc_norm(feat.reshape(B * T, C)))
        patch_logits = self.model.get_classifier()(flat).view(B, self.grid_h, self.grid_w, -1)
        image_logits = patch_logits.mean(dim=(1, 2))
        return {"patch_logits": patch_logits, "image_logits": image_logits}


def build_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "resnet18":
        return ResNet18MIL(num_classes)
    if arch in {"vits32", "vit_small_patch32_224"}:
        return TimmViTMIL(num_classes)
    raise ValueError(f"Unknown synmil arch {arch!r} (expected 'resnet18' or 'vits32').")
