# Rethinking Global Average Pooling: Your Classifier Is Secretly a Multi-Instance Learner

[![arXiv](https://img.shields.io/badge/arXiv-2606.14555-b31b1b.svg)](https://arxiv.org/abs/2606.14555)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for the paper
[*Rethinking Global Average Pooling: Your Classifier Is Secretly a Multi-Instance Learner*](https://arxiv.org/abs/2606.14555).

## Abstract

Modern image classifiers widely adopt global average pooling (GAP) followed by a
linear classification head. This linearity ensures that the image-level logits
equal the average of logits obtained by applying the classification head
pointwise to the feature grid prior to GAP. Consequently, standard classifiers
may inherently retain spatial class evidence that remains recoverable even when
the image-level prediction is incorrect. This structure naturally suggests a
multiple-instance learning (MIL) interpretation, where an image is viewed as a
bag of spatial instances. Within this formulation, we demonstrate that standard
classifiers trained with a single label per image can still learn the intended
classification task in multi-object scenes. We further exploit this property to
decompose image-level logits into a prediction grid, providing a post-hoc
diagnostic to extract spatial class evidence that GAP otherwise obscures. Our
systematic evaluation reveals that off-the-shelf models consistently recover the
ground-truth class within foreground regions. The MIL interpretation further
suggests that common classifier failures reflect known limitations of mean
aggregation.

[Live demo](https://karay.me/examples/lafam/)

## Installation

```bash
git clone https://github.com/<user>/revising_gap.git
cd revising_gap
pip install -e .
```

Requires Python ≥ 3.11. Pretrained backbones are downloaded automatically via `timm`
and `torch.hub`.

## Data preparation

The scripts read datasets from `--data-root` (or the `DATA_ROOT`
environment variable), laid out as:

```
<data-root>/imagenet1k/
    imagenet_class_index.json
    real.json                         # ReaL labels, one list per val image
    LOC_synset_mapping.txt
    ILSVRC/Data/CLS-LOC/val/          # 50k validation JPEGs
    ILSVRC/Annotations/CLS-LOC/val/   # per-image bounding-box XMLs
    imagenet-a/                       # ImageNet-A (wnid subfolders)
<data-root>/coco/
    train2017/  val2017/
    annotations/instances_{train,val}2017.json
```

COCO annotations are auto-detected under either `coco/annotations/` or
`coco/annotations_trainval2017/annotations/` (override with `--coco-ann-dir`).
The synthetic experiment needs no external data — it generates its own.

## Reproducing the results

Each script runs end-to-end from the raw data and prints the corresponding
table; intermediate artifacts (filtered annotations, features, trained heads)
are cached under `--out` (default `results/`).

| Paper | Command |
|---|---|
| **Table 1** — ImageNet bounding-box evaluation | `python scripts/eval_imagenet_bbox.py` |
| **Table 2** — ImageNet-A | `python scripts/eval_imagenet_a.py` |
| **Table 3** — MS-COCO | `python scripts/coco_train_heads.py` then `python scripts/coco_eval.py` |
| Synthetic multi-object experiment | `scripts/synmil_generate.py` then `scripts/synmil_train.py` |
| App. — context-dependence tables | `python scripts/class_diagnostics.py` |
| App. — uncertainty-thresholding figures | `python scripts/uncertainty_thresholding.py` |
| App. — nonlinear-head / `[CLS]` table | `python scripts/eval_nonlinear_heads.py` |

### Main results

```bash
export DATA_ROOT=/path/to/data

python scripts/eval_imagenet_bbox.py          # Table 1
python scripts/eval_imagenet_a.py             # Table 2

python scripts/coco_train_heads.py            # trains 10 linear heads on frozen backbones
python scripts/coco_eval.py                   # Table 3
```

### Synthetic single-label experiment

Scenes of 3–5 geometric symbols where only one visible class is given as the
image-level label. GAP classifiers trained from scratch reach only `E[1/n] ≈ 26%`
image-level accuracy yet localize objects far more accurately in the dense
readout.

```bash
python scripts/synmil_generate.py --output data/synmil \
    --train 500000 --val 50000 --test 50000 --seed 0 --workers 16
python scripts/synmil_train.py --data data/synmil --arch resnet18
python scripts/synmil_train.py --data data/synmil --arch vits32
```

Smaller `--train/--val` counts give a quick smoke test.

### Appendix

```bash
python scripts/class_diagnostics.py           # uses Table 1's per-class CSV
python scripts/uncertainty_thresholding.py
python scripts/eval_nonlinear_heads.py --sink-ckpt-dir /path/to/checkpoints
```

`eval_nonlinear_heads.py` loads ResNet-18 / ViT-S/32 checkpoints trained
separately; point `--sink-ckpt-dir` (or `SINK_CKPT_DIR`) at their directory.

## Repository structure

```
revising_gap/
    models.py        frozen timm backbones, SSL backbones, GAPHead, nonlinear heads
    data.py          ImageNet bbox dataset, transforms, mask→grid projection
    coco.py          COCO datasets + annotation preprocessing
    metrics.py       foreground/background localization statistics
    features.py      GAP feature extraction + linear-head training
    uncertainty.py   confidence/prototype scores for the thresholding ablation
    synmil/          synthetic experiment: generate, dataset, models, eval
scripts/             one entry point per table/figure
```

All paths are passed on the command line; there is no config module.

## Citation

```bibtex
@misc{karjauv2026rethinkingglobalaveragepooling,
      title={Rethinking Global Average Pooling: Your Classifier Is Secretly a Multi-Instance Learner},
      author={Aray Karjauv},
      year={2026},
      eprint={2606.14555},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.14555},
}
```

## License

Released under the [MIT License](LICENSE).
