# Mask-Guided Weighted Pooling: Neutralizing Background Shortcuts via External Vision Priors

Code for **Mask-Guided Attention (MGA)**.

**Mohammedkaif Mohammedrafiq Kalagond, Niramay M. Patel, Rajeev Ranjan Dwivedi, Akshay Agarwal, Vinod K. Kurmi**
Indian Institute of Science Education and Research Bhopal (IISERB)

Paper: [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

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
   **Grad-CAM alternative:** `gradcam/generate_gradcam_masks.py` builds the masks from
   Grad-CAM of a frozen ImageNet ResNet-50 instead (see "Grad-CAM masks" below).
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
   The paper's default is γ = 1.5 (it also reports γ ∈ {2, 3, 4}); to change γ, edit the
   `gamma` variable in the model's `forward()`.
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
├── LICENSE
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
├── gradcam/
│   └── generate_gradcam_masks.py    # Grad-CAM mask source (alternative to SAM)
├── figures/                         # result figures (see "Figures")
│   ├── attention_maps/  tsne/  training_curves/  sam_masks/
├── checkpoints/                     # (git-ignored) put sam_vit_h_4b8939.pth here
├── data/                            # (git-ignored) datasets
└── outputs/                         # (git-ignored) logs, checkpoints and masks written by the scripts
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
| UTKFace | `data/UTKFace/` (`root_dir` in `venilla_utk.py` and `sam_utk.py`) | Flat folder of `<age>_<gender>_<race>_<date>.jpg` files (e.g. <https://www.kaggle.com/datasets/jangedoo/utkface-new>, the link given in the code). |

UTKFace train/val/test splits (80/10/10) are made inside the dataset class by a seeded
shuffle, so they depend on each script's `seed`.

## Running the experiments (in order)

All commands run from the repository root. To change a setting (seed, epochs, γ, paths),
edit the variables named below: there are no CLI flags.

### 1. Generate SAM masks

There is **no standalone mask-generation script**. Each mask-guided script (step 3)
runs SAM over the training set the first time, **if its `train_mask_dir`
(`<masks_base_dir>/train`) does not exist yet or contains no masks**, and then goes on to train. Mask
directories used by the code:

| Script | `masks_base_dir` | Shared with |
|---|---|---|
| `mask_guided/waterbirds/Sam_waterbird.py` | `outputs/waterbirds_masks` | `sam_vit_water.py` |
| `mask_guided/waterbirds/sam_vit_water.py` | `outputs/waterbirds_masks` | `Sam_waterbird.py` |
| `mask_guided/waterbirds/waterbird_sam.py` | `outputs/waterbirds_masks1` (also writes `train/mask_metadata.csv`) | – |
| `mask_guided/bar/sam_bar.py`, `sam_Vit_bar.py` | `outputs/bar_masks` | each other |
| `mask_guided/utkface/sam_utk.py` | `outputs/utkface_masks` (also writes `train/mask_metadata.csv`) | – |

Cautions:
- An empty `<masks_base_dir>/train/` is regenerated automatically. A **partially**
  filled one is not: missing masks become all-zero (no guidance), so delete the folder
  if a mask run was interrupted.
- Masks are indexed by position in the training subset (`<idx>.png`). File lists are
  sorted before the (seeded) shuffle, so the order — and therefore which mask belongs
  to which image — is the same on every machine.

### Grad-CAM masks (alternative mask source)

`gradcam/generate_gradcam_masks.py` produces the Grad-CAM masks used in the paper.
For each training image it:

1. computes Grad-CAM on `layer4` of a frozen ImageNet-pretrained ResNet-50, for the top-1
   ImageNet class;
2. min–max normalizes the heatmap to [0, 1] and thresholds it at τ_GC = 0.5;
3. keeps the largest connected component.

The masks are saved in the same format and order as the SAM masks
(`<out-dir>/train/<idx>.png`), so the mask-guided scripts can use them unchanged:

```bash
python gradcam/generate_gradcam_masks.py --dataset waterbirds   # -> outputs/waterbirds_masks_gradcam
python gradcam/generate_gradcam_masks.py --dataset bar          # -> outputs/bar_masks_gradcam
python gradcam/generate_gradcam_masks.py --dataset utkface --seed 25   # -> outputs/utkface_masks_gradcam
```

Then set `masks_base_dir` in the mask-guided script to that folder (for example
`masks_base_dir = 'outputs/waterbirds_masks_gradcam'`) and run it as usual. Because the
folder already contains masks, the script skips SAM. For UTKFace, `--seed` must equal
the `seed` of `sam_utk.py`, because the training split depends on it.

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
| `baselines/waterbirds/venilla_waterbird.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 42 | 100 | 128 | val WGA | `outputs/water_bird_logs/waterbirds_erm2_42` | main() |
| `baselines/waterbirds/venilla_Vit_waterbird.py` | ViT-B/16 (`ViTForImageClassification`) | Adam 1e-4 | 42 | 100 | 128 | val WGA | `outputs/water_bird_logs/waterbirds_erm2_vit_42` | main() |
| `baselines/bar/vennila_bar.py` | ResNet-50 (hub, IMAGENET1K_V1) | SGD 1e-3, momentum 0.9 | 77 | 100 | 256 | val avg | `outputs/bar_logs/venilla_bar_77` | top |
| `baselines/bar/venilla_Vit_bar.py` | ViT-B/16 (`ViTForImageClassification`) | SGD 1e-3, momentum 0.9 | 77 | 100 | 256 | val avg | `outputs/bar_logs/venilla_vit_bar_77` | top |
| `baselines/utkface/venilla_utk.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 42 | 50 | 128 | val WGA (40 groups) | `outputs/utk_logs/utkface_erm_42` | top |
| `mask_guided/waterbirds/Sam_waterbird.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 77 | 100 | 64 | val WGA | `outputs/water_bird_logs/waterbirds_erm_train_attention_77_3` | main() |
| `mask_guided/waterbirds/waterbird_sam.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 42 | 100 | 64 | val WGA | `outputs/water_bird_logs/waterbirds_erm_train_attention_42_4` | main() |
| `mask_guided/waterbirds/sam_vit_water.py` | ViT-B/16 (`ViTModel`) | Adam 1e-4 | 77 | 100 | 128 | val WGA | `outputs/water_bird_logs/waterbirds_erm_train_attention_vit_77_3` | main() |
| `mask_guided/bar/sam_bar.py` | ResNet-50 (IMAGENET1K_V2) | Adam 1e-4 | 42 | 100 | 256 | val avg | `outputs/bar_logs/erm_logs_with_train_attention_42_3` | top |
| `mask_guided/bar/sam_Vit_bar.py` | ViT-B/16 (`ViTModel`) | Adam 1e-4 | 42 | 100 | 256 | val avg | `outputs/bar_logs/erm_logs_with_train_attention_vit_42_3` | top |
| `mask_guided/utkface/sam_utk.py` | ResNet-50 (hub, IMAGENET1K_V1) | Adam 1e-4 | 25 | 50 | 32 | val WGA (10 groups) | `outputs/utk_logs/utkface_erm_train_attention_25_opt_4.0` | top |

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

## Figures

Qualitative results on Waterbirds. The plotting code for these figures is not included.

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

## Known caveats

- The baselines are not always set up like their mask-guided counterparts. The Waterbirds
  and BAR baselines use resize-only preprocessing (no augmentation), while the mask-guided
  runs use the paired augmentations. The BAR baselines also use SGD (lr 1e-3) instead of Adam.
  For UTKFace, the two scripts use different seeds, batch sizes and group
  definitions. Keep this in mind when comparing results.

## Citation

```bibtex
@article{kalagond2026maskguided,
  title   = {Mask-Guided Weighted Pooling: Neutralizing Background Shortcuts via External Vision Priors},
  author  = {Kalagond, Mohammedkaif Mohammedrafiq and Patel, Niramay M. and Dwivedi, Rajeev Ranjan and Agarwal, Akshay and Kurmi, Vinod K.},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## License

MIT License (see `LICENSE`). Waterbirds, BAR, UTKFace and the SAM checkpoint are distributed
under their own licenses.
