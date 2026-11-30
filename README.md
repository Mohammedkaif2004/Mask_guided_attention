# Mask-Guided Attention: SAM Foreground Masks for Train-Time Attention Pooling (working title)

> **⚠️ Unpublished research — private, do not distribute. All rights reserved.**
> This repository accompanies a paper that is under review / not yet published.
> Do not share, fork, or reuse the code, figures, or logs without the authors' explicit permission.

## Overview

This code studies whether foreground masks produced by the
[Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything)
can steer a classifier towards the object of interest (and away from spurious
background cues) **during training only**. It is evaluated on three benchmarks
with known spurious correlations / group imbalance:

| Dataset | Task | Groups used for evaluation |
|---|---|---|
| Waterbirds (WILDS) | landbird vs. waterbird | label × background (4 groups) |
| BAR (Biased Action Recognition) | 6 action classes | per class (6 groups) |
| UTKFace | gender (2 classes) | gender × race (mask-guided) / gender × race × age group (baseline) |

Each dataset has a **vanilla ERM baseline** and a **mask-guided** variant, with a
ResNet-50 and a ViT-B/16 backbone.

### Method as implemented

1. **Mask generation (SAM ViT-H).** For each *training* image, `SamAutomaticMaskGenerator`
   (`vit_h`, default settings) runs once, and the **largest mask by area** is kept as the
   foreground mask. It is saved as `<masks_dir>/train/<idx>.png`, where `idx` is the
   image's position in the training subset. Validation/test images never get masks.
2. **Paired augmentation.** During training, the image and its mask get the same
   random rotation (±15°), horizontal flip, resize to 256 and random 224 crop. Colour
   jitter (brightness/contrast/saturation 0.8–1.2) is applied to the image only.
   (`sam_vit_water.py` resizes to 224 before the 224 crop.)
3. **Mask-weighted pooling.** The mask is downsampled (nearest) to the feature grid and
   turned into a weight map `W = 1 + (γ − 1)·M`, so foreground locations get weight γ
   and background locations get weight 1. Features are pooled as `Σ(F·W) / ΣW`:
   - **ResNet-50:** over the 7×7 `layer4` feature map, replacing global average pooling.
   - **ViT-B/16 (`google/vit-base-patch16-224`):** over the 14×14 patch tokens (CLS token
     excluded), replacing the CLS token.

   γ = 3.0 (BAR, `Sam_waterbird.py`, `sam_vit_water.py`) or γ = 4.0 (`waterbird_sam.py`, `sam_utk.py`).
   If every mask in a batch is empty, the model falls back to standard pooling.
4. **Training-only guidance.** Training uses plain cross-entropy (ERM) with
   Adam (lr 1e-4, weight decay 1e-4) and cosine annealing. At validation/test time the
   model is called with `mask=None`, so it uses standard GAP / CLS pooling and **SAM is
   not needed at inference**.
5. **Model selection.** Waterbirds and UTKFace keep the checkpoint with the best
   validation **worst-group** accuracy. BAR keeps the best validation **average** accuracy.
   BAR has no official validation split, so its test split is divided 50/50 (seeded) into
   validation and test.

The baselines use the same backbones without masks or mask-weighted pooling (details per
script below).

## Repository structure

```
Mask_guided_attention/
├── README.md
├── requirements.txt
├── .gitignore
├── baselines/                       # vanilla ERM (no masks)
│   ├── waterbirds/
│   │   ├── venilla_waterbird.py     # ResNet-50
│   │   └── venilla_Vit_waterbird.py # ViT-B/16
│   ├── bar/
│   │   ├── vennila_bar.py           # ResNet-50
│   │   └── venilla_Vit_bar.py       # ViT-B/16
│   └── utkface/
│       └── venilla_utk.py           # ResNet-50
├── mask_guided/                     # SAM mask generation + mask-guided training
│   ├── waterbirds/
│   │   ├── Sam_waterbird.py         # ResNet-50, γ=3, seed 77 (+ mask visualisations)
│   │   ├── waterbird_sam.py         # ResNet-50, γ=4, seed 42 (+ mask_metadata.csv)
│   │   └── sam_vit_water.py         # ViT-B/16, γ=3, seed 77
│   ├── bar/
│   │   ├── sam_bar.py               # ResNet-50, γ=3
│   │   └── sam_Vit_bar.py           # ViT-B/16, γ=3
│   └── utkface/
│       └── sam_utk.py               # ResNet-50, γ=4, + fairness metrics
├── figures/                         # result figures (see "Figures")
│   ├── attention_maps/  tsne/  training_curves/  sam_masks/
├── checkpoints/                     # (git-ignored) put sam_vit_h_4b8939.pth here
├── data/                            # (git-ignored) datasets
└── outputs/                         # run outputs; only small text logs are tracked
    ├── bar_logs/<run>/              # *.log, test*.txt  (best_*.pth ignored)
    ├── water_bird_logs/<run>/       # *.log, test_results.txt (best_model.pth ignored)
    ├── bar_masks/                   # (git-ignored) generated SAM masks for BAR
    └── waterbirds_masks2/           # (git-ignored) SAM mask visualisations for Waterbirds
```

There is no shared module, and no script imports another: every script is standalone.
None of the scripts take command-line arguments. Hyper-parameters and paths are
**hard-coded variables** near the top of each file (or inside `main()` for the Waterbirds
scripts).

## Setup

```bash
# Python 3.8+ (the exact version used originally was not recorded; 3.10 is a safe choice)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA GPU is expected. All Waterbirds scripts except `waterbird_sam.py` hard-code `'cuda'`,
and SAM ViT-H mask generation is slow on CPU. The first run also needs internet access to
download ImageNet weights (`torch.hub` `pytorch/vision:v0.10.0` / torchvision), the
`google/vit-base-patch16-224` weights (Hugging Face), and Waterbirds (WILDS).

### SAM checkpoint

Every mask-guided script calls `sam_model_registry['vit_h']` with
`ckpt_path = 'checkpoints/sam_vit_h_4b8939.pth'`. Download the official **ViT-H** checkpoint
listed in the facebookresearch/segment-anything README:

```bash
mkdir -p checkpoints
curl -L -o checkpoints/sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

## Dataset preparation

**All paths are relative to the repository root. Run every command from the repo root.**

| Dataset | Path expected by the code | Notes |
|---|---|---|
| Waterbirds | `data/` (`root_dir = 'data'`) | Downloaded automatically by WILDS (`get_dataset("waterbirds", root_dir="data", download=True)`) into `data/waterbirds_v1.0/`. Mask generation reads images from `data/waterbirds_v1.0/<path from metadata>`. |
| BAR | `data/BAR/train/` and `data/BAR/test/` (`root_dir = 'data/BAR'`) | Flat folders of images, with the class taken from the filename prefix before the first `_`: `climbing_*`, `diving_*`, `fishing_*`, `racing_*`, `throwing_*`, `pole_*` (pole vaulting). Dataset: Nam et al., 2020, <https://github.com/alinlab/BAR>. |
| UTKFace (baseline) | `data/utkface/` (`root_dir` in `venilla_utk.py`) | Flat folder of `<age>_<gender>_<race>_<date>.jpg` files (e.g. <https://www.kaggle.com/datasets/jangedoo/utkface-new>, the link given in the code). |
| UTKFace (mask-guided) | `utk/UTKFace/` (`root_dir` in `sam_utk.py`) | Same files. **The two UTK scripts use different paths.** Either symlink one to the other or edit `root_dir`. |

UTKFace train/val/test splits (80/10/10) are made inside the dataset class by a seeded
shuffle, so they depend on each script's `seed`.

## Running the experiments (in order)

All commands run from the repository root. To change a setting (seed, epochs, γ, paths),
edit the variables named below: there are no CLI flags.

### 1. Generate SAM masks

There is **no standalone mask-generation script**. Each mask-guided script (step 3)
runs SAM over the training set the first time, **if its `train_mask_dir`
(`<masks_base_dir>/train`) does not exist yet**, and then goes on to train. Mask
directories used by the code:

| Script | `masks_base_dir` | Shared with |
|---|---|---|
| `mask_guided/waterbirds/Sam_waterbird.py` | `outputs/waterbirds_masks` | `sam_vit_water.py` |
| `mask_guided/waterbirds/sam_vit_water.py` | `outputs/waterbirds_masks` | `Sam_waterbird.py` |
| `mask_guided/waterbirds/waterbird_sam.py` | `outputs/waterbirds_masks1` (also writes `train/mask_metadata.csv`) | – |
| `mask_guided/bar/sam_bar.py`, `sam_Vit_bar.py` | `outputs/bar_masks` | each other |
| `mask_guided/utkface/sam_utk.py` | `outputs/utkface_masks` (also writes `train/mask_metadata.csv`) | – |

Cautions:
- If `<masks_base_dir>/train/` exists but is **empty or incomplete**, generation is
  skipped and missing masks silently become all-zero masks, which means no guidance.
  Delete the folder to regenerate.
- Masks are indexed by position in the training subset (`<idx>.png`). For BAR and
  UTKFace that order comes from `os.listdir` (plus a seeded shuffle for UTKFace), so
  only reuse masks generated on the same filesystem/copy of the data.
- `outputs/bar_masks/train/` already holds masks for the BAR training set (git-ignored).
  `outputs/waterbirds_masks2/` holds only `train_visualizations/` (its `train/` is empty),
  and no script points to it.

### 2. Train the vanilla (ERM) baselines

```bash
python baselines/waterbirds/venilla_waterbird.py       # ResNet-50
python baselines/waterbirds/venilla_Vit_waterbird.py   # ViT-B/16
python baselines/bar/vennila_bar.py                    # ResNet-50
python baselines/bar/venilla_Vit_bar.py                # ViT-B/16
python baselines/utkface/venilla_utk.py                # ResNet-50
```

### 3. Train the mask-guided models (generates masks on first run)

```bash
python mask_guided/waterbirds/Sam_waterbird.py   # ResNet-50, γ=3
python mask_guided/waterbirds/waterbird_sam.py   # ResNet-50, γ=4
python mask_guided/waterbirds/sam_vit_water.py   # ViT-B/16, γ=3
python mask_guided/bar/sam_bar.py                # ResNet-50, γ=3
python mask_guided/bar/sam_Vit_bar.py            # ViT-B/16, γ=3
python mask_guided/utkface/sam_utk.py            # ResNet-50, γ=4
```

### Per-script settings and outputs

"Where to edit" means where the hard-coded variables live: *top* = module-level
variables (`root_dir`, `batch_size`, `epochs`, `seed`, `log_dir`, `masks_base_dir`,
`ckpt_path`, `num_workers`); *main()* = `root_dir`, `log_dir`, `masks_base_dir`,
`ckpt_path` inside `main()`, with the seed in `set_seed(...)` and the batch size in the
`get_*_loader(...)` calls. γ is the `gamma` variable in the model's `forward()`.

| Script | Backbone | Optimiser | Seed | Epochs | Batch | Selection | `log_dir` | Edit |
|---|---|---|---|---|---|---|---|---|
| `baselines/waterbirds/venilla_waterbird.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 42 | 100 | 128 | val WGA | `outputs/waterbirds_erm2_42` | main() |
| `baselines/waterbirds/venilla_Vit_waterbird.py` | ViT-B/16 (`ViTForImageClassification`) | Adam 1e-4 | 42 | 100 | 128 | val WGA | `outputs/waterbirds_erm2_42` ⚠ same as above | main() |
| `baselines/bar/vennila_bar.py` | ResNet-50 (hub, IMAGENET1K_V1) | SGD 1e-3, momentum 0.9 | 77 | 100 | 256 | val avg | `outputs/bar_logs/venilla_bar_77` | top |
| `baselines/bar/venilla_Vit_bar.py` | ViT-B/16 (`ViTForImageClassification`) | SGD 1e-3, momentum 0.9 | 77 | 100 | 256 | val avg | `outputs/bar_logs/venilla_bar_77` ⚠ same as above | top |
| `baselines/utkface/venilla_utk.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 42 | 50 | 128 | val WGA (40 groups) | `outputs/utkface_erm_42` | top |
| `mask_guided/waterbirds/Sam_waterbird.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 77 | 100 | 64 | val WGA | `outputs/water_logs/waterbirds_erm_train_attention_77_3` | main() |
| `mask_guided/waterbirds/waterbird_sam.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 42 | 100 | 64 | val WGA | `outputs/water_logs/waterbirds_erm_train_attention_42_4` | main() |
| `mask_guided/waterbirds/sam_vit_water.py` | ViT-B/16 (`ViTModel`) | Adam 1e-4 | 77 | 100 | 128 | val WGA | `outputs/waterbirds_erm_train_attention_77_3` | main() |
| `mask_guided/bar/sam_bar.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 42 | 100 | 256 | val avg | `outputs/bar_logs/erm_logs_with_train_attention_42_3` | top |
| `mask_guided/bar/sam_Vit_bar.py` | ViT-B/16 (`ViTModel`) | Adam 1e-4 | 42 | 100 | 256 | val avg | `outputs/bar_logs/erm_logs_with_train_attention_42_3` ⚠ same as above | top |
| `mask_guided/utkface/sam_utk.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 25 | 50 | 32 | val WGA (10 groups) | `outputs/utk_logs/utkface_erm_train_attention_25_opt_4.0` | top |

⚠ Several ResNet/ViT pairs write to the **same `log_dir`** and overwrite each other's
checkpoint and results. Change `log_dir` before running the second script of a pair.

Each run writes to its `log_dir`:
- `erm_training.log` (baselines for BAR: `trainer_training.log`): per-epoch validation metrics.
- `best_model.pth` (BAR baselines: `best_avg_model.pth`): best checkpoint (git-ignored).
- `test_results.txt` (BAR baselines: `test.txt`): test average / worst-group / per-group accuracy.
  `sam_utk.py` also reports equalized odds, demographic parity, calibration, TPR
  difference and accuracy parity.

Mask-guided scripts also write `train/<idx>.png` masks to `masks_base_dir`. `Sam_waterbird.py`,
`sam_vit_water.py`, `sam_bar.py` and `sam_Vit_bar.py` additionally save an overlay per
augmented training sample to `<masks_base_dir>/train_visualizations/<idx>_vis.png`
(rewritten every epoch).

The existing logs in `outputs/bar_logs/` and `outputs/water_bird_logs/` come from earlier
runs. The code at that time wrote under a `CV_project/` prefix (and `water_logs/` instead of
`water_bird_logs/`). Their checkpoints are kept locally but are not tracked.

## Figures

None of the scripts in this repository generate the figures below. The plotting /
visualisation code is not included, so the descriptions only cover what the images
and their file names show.

**Heatmap overlays on Waterbirds samples: vanilla (left) vs. mask-guided "attention" model (right)**

| Sample | Vanilla | Mask-guided |
|---|---|---|
| 10 | ![](figures/attention_maps/10_vanilla.png) | ![](figures/attention_maps/10_attention.png) |
| 14 | ![](figures/attention_maps/14_vanilla.png) | ![](figures/attention_maps/14_attention.png) |
| 26 | ![](figures/attention_maps/26_vanilla.png) | ![](figures/attention_maps/26_attention.png) |
| 28 | ![](figures/attention_maps/28_vanilla.png) | ![](figures/attention_maps/28_attention.png) |
| 29 | ![](figures/attention_maps/29_vanilla.png) | ![](figures/attention_maps/29_attention.png) |

**t-SNE of learned features (n = 1000), coloured by background (land/water)**

| Vanilla | Mask-guided |
|---|---|
| ![](figures/tsne/tsne_vanilla.png) | ![](figures/tsne/tsne_attention.png) |

**Training accuracy / loss, vanilla vs. attention (seed 42)**

| Accuracy | Loss |
|---|---|
| ![](figures/training_curves/train_accuracy_comparison.png) | ![](figures/training_curves/train_loss_comparison.png) |

**Example SAM foreground masks on Waterbirds** (`figures/sam_masks/`, named
`<label>_<background>_{original,mask}_<k>.png`)

| Original | SAM mask |
|---|---|
| ![](figures/sam_masks/waterbird_land_original_1.png) | ![](figures/sam_masks/waterbird_land_mask_1.png) |
| ![](figures/sam_masks/waterbird_land_original_2.png) | ![](figures/sam_masks/waterbird_land_mask_2.png) |
| ![](figures/sam_masks/landbird_water_original_3.png) | ![](figures/sam_masks/landbird_water_mask_3.png) |
| ![](figures/sam_masks/landbird_land_original_6.png) | ![](figures/sam_masks/landbird_land_mask_6.png) |

(`landbird_land_original_2.png` is a 0-byte file in the working copy. It is git-ignored
until it is restored.)

## Known issues (left unchanged so the code matches the reported runs)

- `Sam_waterbird.py` / `sam_vit_water.py`: the mask-visualisation loop
  `for y, x in zip(boundary_pixels[0], boundary_pixels[1])` overwrites the image `x` and
  label `y`. `sam_bar.py` already uses `y_coord, x_coord` here. Expect a crash whenever a
  non-empty mask is visualised, unless `vis_dir` is disabled or the loop variables are renamed.
- `sam_utk.py` has a comment that says "Use smaller ViT-B model", but the code loads `vit_h`.
- The baselines are not always set up like their mask-guided counterparts. The Waterbirds
  and BAR baselines use resize-only preprocessing (no augmentation), while the mask-guided
  runs use the paired augmentations. The BAR baselines also use SGD (lr 1e-3) instead of Adam.
  For UTKFace, the two scripts use different seeds, batch sizes, dataset paths and group
  definitions. Keep this in mind when comparing results.

## Citation

The paper is currently **under review / unpublished**. Citation information will be added
after publication. Until then, please do not cite or distribute this work.

```bibtex
@unpublished{mask_guided_attention,
  title  = {TBD},
  author = {TBD},
  note   = {Under review},
  year   = {TBD}
}
```

## License

All rights reserved. No license is granted to use, copy, modify, or distribute this code
or its accompanying materials.
