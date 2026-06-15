"""Synthetic multi-object experiment (single-label supervision).

Each 224x224 scene contains 3-5 geometric symbols from 20 classes; only one
visible class is given as the image-level training target. We train GAP-based
classifiers (ResNet-18, ViT-S/32) from scratch and check whether their dense
class-score maps localize the correct class on every object despite the
deliberately incomplete supervision.

    generate   geometric-symbol scene renderer + dataset writer
    dataset    SynMILDataset (image, target, optional semantic mask)
    models     ResNet18MIL / TimmViTMIL (classifier applied before mean pooling)
    eval       image-level Top-1 accuracy and dense localization (Loc.)
"""
