"""Models.

Every model exposes ``grid_size`` and ``feat_dim`` and produces a *dense
readout*: the classification head applied at every spatial location, giving a
``[B, G, G, K]`` class-score map. Image-level logits are the spatial mean of
that map (GAP), which is what the paper's argument rests on.

Three groups:
  * ``_PatchClassifierBase`` subclasses -- pretrained timm classifiers whose
    own head is reused per location (ImageNet Table 1 baselines + COCO
    end-to-end ResNet/ViT).
  * ``SpatialBackbone`` subclasses -- frozen self-supervised / contrastive
    backbones that output only features; a separately trained ``GAPHead`` turns
    them into classifiers (COCO Table 3).
  * Nonlinear-head models (``ResNet18Patch``, ``ViT_S32_Patch``, ``MLPHead``)
    used for the appendix FC/MLP/[CLS] control.
"""

from abc import ABC, abstractmethod
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import timm


class L2Norm(nn.Module):
    """Channel-wise L2 normalization."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=-1)


class GAPHead(nn.Module):
    """Linear classifier over feature vectors.

    L2-normalize, dropout (p=0.3), then a single linear layer. Used on
    GAP-pooled features at training time and on per-cell spatial features at
    evaluation time. When a frozen ``backbone`` is attached, ``forward``
    returns ``(dense_logits, dense_features, image_logits)``.
    """

    def __init__(self, feat_dim, num_classes, backbone=None, dropout=0.3):
        super().__init__()

        self.forward_features = None
        if backbone is not None:
            backbone.eval()
            # bypass registering backbone parameters
            object.__setattr__(self, "forward_features", backbone)
            self.grid_size = backbone.grid_size

        self.clf = nn.Sequential(
            OrderedDict(
                [
                    ("norm", L2Norm()),
                    ("dropout", nn.Dropout(dropout)),
                    ("linear", nn.Linear(feat_dim, num_classes)),
                ]
            )
        )

    def get_classifier(self):
        return self.clf

    def forward(self, x: torch.Tensor):
        logits = None
        feat = None
        if self.forward_features is not None:
            with torch.inference_mode():
                feat = self.forward_features(x)            # [B, C, H, W]
                x = feat.mean(dim=(2, 3))                  # GAP over spatial grid
                B, C, H, W = feat.shape
                feat = feat.view(B, C, -1).permute(0, 2, 1).contiguous()  # [B, HW, C]
                logits = self.clf(feat.reshape(B * H * W, C)).view(B, H, W, -1)
                feat = feat.view(B, H, W, C)
        return logits, feat, self.clf(x)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.forward_features is not None:
            self.forward_features._apply(fn, recurse=recurse)
        return self


# ─────────────────────────── timm patch classifiers ───────────────────────────


class _PatchClassifierBase(nn.Module):
    """Shared forward: per-patch logits, patch features, and image-level logits."""

    def _init_model(self, model_name, pretrained=True, **kwargs):
        self.model = timm.create_model(model_name, pretrained=pretrained, **kwargs)
        object.__setattr__(self, "cls", self.model.get_classifier())

    def _to_patches(self, feat):
        return feat.permute(0, 2, 3, 1).contiguous()

    def forward(self, x):
        feat = self.model.forward_features(x)
        img_logits = self.model.forward_head(feat)

        patches = self._to_patches(feat)
        B, H, W, C = patches.shape
        logits = self.cls(patches.reshape(B * H * W, C)).view(B, H, W, -1)
        return logits, patches, img_logits


class ViTGAP(_PatchClassifierBase):
    feat_dim = 384
    grid_size = 7
    model_family = "vit"

    def __init__(self, num_classes, model_name="vit_small_patch32_224"):
        super().__init__()
        self._init_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            class_token=False,
            global_pool="avg",
            drop_rate=0.1,
            drop_path_rate=0.1,
        )

    def _to_patches(self, feat):
        B, T, C = feat.shape
        return feat.view(B, self.grid_size, self.grid_size, C)


class ViTCLS(_PatchClassifierBase):
    feat_dim = 384
    grid_size = 7
    model_family = "vit"

    def __init__(self, num_classes, model_name="vit_small_patch32_224"):
        super().__init__()
        self._init_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            class_token=True,
            global_pool="token",
            drop_rate=0.1,
            drop_path_rate=0.1,
        )

    def _to_patches(self, feat):
        patches = feat[:, self.model.num_prefix_tokens:]
        B, T, C = patches.shape
        return patches.view(B, self.grid_size, self.grid_size, C)


class ResNetGAP(_PatchClassifierBase):
    feat_dim = 512
    grid_size = 7
    model_family = "cnn"

    def __init__(self, num_classes, model_name="resnet18"):
        super().__init__()
        self._init_model(model_name, pretrained=False, num_classes=num_classes)


# ===== ImageNet-pretrained classification baselines (Table 1) =====


class ResNet50TV2IN1K(_PatchClassifierBase):
    feat_dim = 2048
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        self._init_model("resnet50.tv2_in1k")


class ConvNeXtBaseIN1K(_PatchClassifierBase):
    feat_dim = 1024
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        self._init_model("convnext_base.fb_in1k")


class EfficientNetB0IN1K(_PatchClassifierBase):
    feat_dim = 1280
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        self._init_model("tf_efficientnet_b0.ns_jft_in1k")


class SwinBaseIN1K(_PatchClassifierBase):
    feat_dim = 1024
    grid_size = 7
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self._init_model("swin_base_patch4_window7_224.ms_in1k")

    def _to_patches(self, feat):
        return feat  # already [B, H, W, C]


class ViTBasePatch16IN1K(_PatchClassifierBase):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self._init_model("vit_base_patch16_224.orig_in21k_ft_in1k")

    def _to_patches(self, tokens):
        patches = tokens[:, self.model.num_prefix_tokens:]
        B, T, C = patches.shape
        return patches.view(B, self.grid_size, self.grid_size, C)


class MaxViTBaseIN1K(_PatchClassifierBase):
    feat_dim = 768
    grid_size = 7
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self._init_model("maxvit_base_tf_224.in1k")

    def forward(self, x):
        feat = self.model.forward_features(x)          # [B, 768, 7, 7]
        img_logits = self.model.forward_head(feat)

        B, C, H, W = feat.shape
        feat = self.model.head.norm(feat)
        tokens = feat.permute(0, 2, 3, 1).contiguous().reshape(B * H * W, C)
        tokens = self.model.head.pre_logits(tokens)
        tokens = self.model.head.drop(tokens)
        logits = self.model.head.fc(tokens).view(B, H, W, -1)
        patches = tokens.view(B, H, W, C)
        return logits, patches, img_logits


# The five ImageNet baselines, in paper-table order.
IMAGENET_BASELINES = [
    ("EfficientNet", EfficientNetB0IN1K),
    ("ResNet-50", ResNet50TV2IN1K),
    ("ConvNeXt", ConvNeXtBaseIN1K),
    ("Swin", SwinBaseIN1K),
    ("MaxViT", MaxViTBaseIN1K),
]


# ───────────────────────── frozen feature backbones (Table 3) ─────────────────────────


class SpatialBackbone(nn.Module, ABC):
    """Frozen backbone returning spatial features ``[B, feat_dim, grid, grid]``."""

    feat_dim: int
    grid_size: int
    model_family: str

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for attr in ("feat_dim", "grid_size", "model_family"):
            if not hasattr(cls, attr):
                raise TypeError(
                    f"Subclass {cls.__name__} must define class attribute '{attr}'."
                )

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ...


def _tokens_to_grid(patches, feat_dim, grid_size):
    """[B, N, C] token sequence -> [B, C, grid, grid]."""
    B = patches.shape[0]
    return patches.transpose(1, 2).reshape(B, feat_dim, grid_size, grid_size)


class DINOv1ResNet50(SpatialBackbone):
    feat_dim = 2048
    grid_size = 7
    model_family = "cnn"
    _WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dino/dino_resnet50_pretrain/dino_resnet50_pretrain.pth"

    def __init__(self):
        super().__init__()
        full = tv_models.resnet50(weights=None)
        ckpt = torch.hub.load_state_dict_from_url(self._WEIGHTS_URL, map_location="cpu")
        full.load_state_dict(ckpt, strict=False)
        self.backbone = nn.Sequential(*list(full.children())[:-2])

    def forward(self, x):
        return self.backbone(x)


class DINOv1ViTB16(SpatialBackbone):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("vit_base_patch16_224.dino", pretrained=True)

    def forward(self, x):
        tokens = self.model.forward_features(x)
        patches = tokens[:, self.model.num_prefix_tokens:]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


class DINOv2ViTB14(SpatialBackbone):
    feat_dim = 768
    grid_size = 16
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitb14", pretrained=True
        )

    def forward(self, x):
        out = self.model.forward_features(x)
        patches = out["x_norm_patchtokens"]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


class DINOv3ConvNext(SpatialBackbone):
    feat_dim = 1024
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("convnext_base.dinov3_lvd1689m", pretrained=True)

    def forward(self, x):
        return self.model.forward_features(x)


class DINOv3ViTB16(SpatialBackbone):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("vit_base_patch16_dinov3", pretrained=True)

    def forward(self, x):
        patches = self.model.forward_features(x)
        patches = patches[:, self.model.num_prefix_tokens:]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


class CLIPResNet50(SpatialBackbone):
    feat_dim = 2048
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        model = timm.create_model("resnet50_clip.openai", pretrained=True)
        model.reset_classifier(0, "")
        self.model = model

    def forward(self, x):
        return self.model(x)


class CLIPConvNext(SpatialBackbone):
    feat_dim = 1024
    grid_size = 7
    model_family = "cnn"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("convnext_base.clip_laion2b", pretrained=True)

    def forward(self, x):
        return self.model.forward_features(x)


class CLIPViTB16(SpatialBackbone):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("vit_base_patch16_clip_224.openai", pretrained=True)

    def forward(self, x):
        tokens = self.model.forward_features(x)
        patches = tokens[:, self.model.num_prefix_tokens:]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


class MAEViTB16(SpatialBackbone):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("vit_base_patch16_224.mae", pretrained=True)

    def forward(self, x):
        tokens = self.model.forward_features(x)
        patches = tokens[:, self.model.num_prefix_tokens:]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


class BEiTv3ViTB16(SpatialBackbone):
    feat_dim = 768
    grid_size = 14
    model_family = "vit"

    def __init__(self):
        super().__init__()
        self.model = timm.create_model("beit3_base_patch16_224.pt", pretrained=True)

    def forward(self, x):
        tokens = self.model.forward_features(x)
        patches = tokens[:, self.model.num_prefix_tokens:]
        return _tokens_to_grid(patches, self.feat_dim, self.grid_size)


# COCO frozen backbones, in paper-table order: (display name, class).
COCO_BACKBONES = [
    ("CLIPResNet-50", CLIPResNet50),
    ("CLIPConvNeXt", CLIPConvNext),
    ("CLIPViT-B/16", CLIPViTB16),
    ("DINOv1ResNet-50", DINOv1ResNet50),
    ("DINOv1ViT-B/16", DINOv1ViTB16),
    ("DINOv2ViT-B/14", DINOv2ViTB14),
    ("DINOv3ViT-B/16", DINOv3ViTB16),
    ("DINOv3ConvNeXt", DINOv3ConvNext),
    ("MAEViT-B/16", MAEViTB16),
    ("BEiT-3 ViT-B/16", BEiTv3ViTB16),
]


# ─────────────────────────── nonlinear-head control ───────────────────────────


def _replace_classifier(model: nn.Module, new_head: nn.Module) -> None:
    """Replace the layer returned by ``model.get_classifier()`` in place."""
    target = model.get_classifier()
    for name, child in model.named_children():
        if child is target:
            setattr(model, name, new_head)
            return
    raise RuntimeError(f"could not locate classifier on {type(model).__name__}")


class MLPHead(nn.Module):
    """Three-layer head: [Linear, BN1d, ReLU] x 2 -> Linear."""

    def __init__(self, in_features: int, num_classes: int, hidden: int | None = None):
        super().__init__()
        self.num_classes = num_classes
        h = hidden or in_features
        self.net = nn.Sequential(
            nn.Linear(in_features, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True),
            nn.Linear(h, h),           nn.BatchNorm1d(h), nn.ReLU(inplace=True),
            nn.Linear(h, num_classes),
        )

    @property
    def out_features(self) -> int:
        return self.num_classes

    def forward(self, x):
        return self.net(x)


class ResNet18Patch(nn.Module):
    """ResNet-18 with the classifier applied per spatial location -> (B, H, W, K)."""

    feat_dim = 512
    grid_size = 7

    def __init__(self, num_classes, head: nn.Module | None = None, pretrained: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.model = timm.create_model("resnet18", pretrained=pretrained, num_classes=num_classes)
        if head is not None:
            _replace_classifier(self.model, head)

    def forward(self, x):
        feat = self.model.forward_features(x)              # (B, 512, H, W)
        feat = feat.permute(0, 2, 3, 1).contiguous()       # (B, H, W, 512)
        B, H, W, C = feat.shape
        flat = feat.reshape(B * H * W, C)
        return self.model.get_classifier()(flat).view(B, H, W, -1)


class ViT_S32_Patch(nn.Module):
    """ViT-Small/32 with the classifier applied per token -> (B, H, W, K)."""

    feat_dim = 384
    grid_size = 7

    def __init__(self, num_classes, head: nn.Module | None = None):
        super().__init__()
        self.num_classes = num_classes
        self.model = timm.create_model(
            "vit_small_patch32_224",
            num_classes=num_classes,
            class_token=False,
            global_pool="avg",
            drop_rate=0.1,
            drop_path_rate=0.1,
        )
        if head is not None:
            _replace_classifier(self.model, head)

    def forward(self, x):
        feat = self.model.forward_features(x)              # (B, T, 384)
        B, T, C = feat.shape
        flat = self.model.fc_norm(feat.reshape(B * T, C))
        out = self.model.get_classifier()(flat)
        return out.view(B, self.grid_size, self.grid_size, -1)
