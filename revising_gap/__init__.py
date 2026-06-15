"""Minimal reproduction package for the dense-readout (GAP-as-MIL) experiments.

The public surface is intentionally small and flat:

    models       frozen timm backbones + linear/MLP heads
    data         ImageNet bounding-box dataset and image/mask transforms
    coco         MS-COCO datasets and annotation preprocessing
    metrics      foreground/background localization statistics
    features     spatial-feature extraction and linear-head training
    uncertainty  confidence/prototype scores for the thresholding ablation
"""
