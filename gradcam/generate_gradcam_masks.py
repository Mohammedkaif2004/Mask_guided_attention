"""Grad-CAM foreground masks for Mask-Guided Attention (MGA).

This is the Grad-CAM mask source described in the paper, an alternative to the
SAM masks. For every training image:

  1. run a frozen ImageNet-pretrained ResNet-50 and compute Grad-CAM on
     `layer4` for its top-1 ImageNet class (the dataset labels are not
     ImageNet classes, so the classifier's own prediction is used);
  2. upsample the heatmap to the image resolution and min-max normalize it
     to [0, 1];
  3. binarize it at tau_GC = 0.5;
  4. keep the largest connected component.

The masks are written exactly like the SAM masks of the mask-guided scripts:
`<out-dir>/train/<idx>.png` (0 = background, 255 = foreground), where `idx` is
the image's position in the training set as built by those scripts. To train
with Grad-CAM masks, set `masks_base_dir` in the mask-guided script to the
same `--out-dir`. The script then finds the masks and skips SAM.

Usage (from the repository root):

    python gradcam/generate_gradcam_masks.py --dataset waterbirds
    python gradcam/generate_gradcam_masks.py --dataset bar
    python gradcam/generate_gradcam_masks.py --dataset utkface --seed 25

Default output folders: outputs/waterbirds_masks_gradcam,
outputs/bar_masks_gradcam, outputs/utkface_masks_gradcam.
"""
import argparse
import csv
import os
import random
import re

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights


# ---------------------------------------------------------------------------
# Training images, in the same order as the mask-guided scripts
# ---------------------------------------------------------------------------
def waterbirds_train_paths(root_dir, download=False):
    """Same order as mask_guided/waterbirds/*.py: WILDS train subset order."""
    from wilds import get_dataset
    dataset = get_dataset(dataset="waterbirds", root_dir=root_dir, download=download)
    subset = dataset.get_subset("train")
    full, indices = subset.dataset, subset.indices
    return [os.path.join(root_dir, "waterbirds_v1.0", full._input_array[i]) for i in indices]


def bar_train_paths(root_dir):
    """Same order as FlatBARImageFolder in mask_guided/bar/*.py (data/BAR/train)."""
    classes = {"climbing", "diving", "fishing", "racing", "throwing", "pole vaulting"}
    folder = os.path.join(root_dir, "train")
    paths = []
    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        class_name = filename.split("_")[0].lower()
        if class_name == "pole":
            class_name = "pole vaulting"
        if class_name not in classes:
            continue
        path = os.path.join(folder, filename)
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            continue  # skipped by the training script as well
        paths.append(path)
    return paths


def utkface_train_paths(root_dir, seed):
    """Same order as UTKFaceDataset(split='train') in mask_guided/utkface/sam_utk.py.

    The split depends on the script's `seed` (25 in sam_utk.py): pass the same
    value with --seed.
    """
    samples = []
    for filename in sorted(os.listdir(root_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        match = re.match(r"(\d+)_(\d)_(\d)_.*\.jpg", filename, re.IGNORECASE)
        if not match:
            continue
        _, gender, race = map(int, match.groups())
        if gender not in [0, 1] or race not in [0, 1, 2, 3, 4]:
            continue
        path = os.path.join(root_dir, filename)
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception:
            continue
        samples.append((path, gender, race))
    random.seed(seed)
    random.shuffle(samples)
    train_size = int(0.8 * len(samples))
    return [s[0] for s in samples[:train_size]]


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------
class GradCAM:
    """Grad-CAM on layer4 of a frozen ImageNet-pretrained ResNet-50."""

    def __init__(self, device):
        self.device = device
        self.model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.activations = None
        self.model.layer4.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inputs, output):
        output.retain_grad()
        self.activations = output

    def heatmap(self, image):
        """Return the Grad-CAM heatmap of `image` (PIL RGB), min-max normalized to
        [0, 1], at the image's native resolution (H, W)."""
        x = self.transform(image).unsqueeze(0).to(self.device).requires_grad_(True)
        logits = self.model(x)
        target = int(logits.argmax(dim=1))
        self.model.zero_grad(set_to_none=True)
        logits[0, target].backward()

        acts = self.activations                                   # (1, 2048, 7, 7)
        weights = acts.grad.mean(dim=(2, 3), keepdim=True)         # (1, 2048, 1, 1)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))   # (1, 1, 7, 7)
        cam = F.interpolate(cam, size=(image.height, image.width), mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.detach().cpu().numpy()


def largest_connected_component(mask):
    """Keep the largest 8-connected foreground component of a boolean mask."""
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n <= 1:
        return mask.astype(bool)
    sizes = ndimage.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate Grad-CAM foreground masks for MGA training.")
    parser.add_argument("--dataset", required=True, choices=["waterbirds", "bar", "utkface"])
    parser.add_argument("--root-dir", default=None,
                        help="Dataset root. Default: data (waterbirds), data/BAR (bar), data/UTKFace (utkface).")
    parser.add_argument("--out-dir", default=None,
                        help="Default: outputs/<dataset>_masks_gradcam. Masks go to <out-dir>/train/<idx>.png.")
    parser.add_argument("--threshold", type=float, default=0.5, help="tau_GC (paper: 0.5).")
    parser.add_argument("--seed", type=int, default=25,
                        help="UTKFace only: the split seed of sam_utk.py (default 25).")
    parser.add_argument("--download", action="store_true", help="Waterbirds only: let WILDS download the data.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    default_roots = {"waterbirds": "data", "bar": "data/BAR", "utkface": "data/UTKFace"}
    root_dir = args.root_dir or default_roots[args.dataset]
    out_dir = args.out_dir or os.path.join("outputs", f"{args.dataset}_masks_gradcam")
    mask_dir = os.path.join(out_dir, "train")
    os.makedirs(mask_dir, exist_ok=True)

    if args.dataset == "waterbirds":
        paths = waterbirds_train_paths(root_dir, args.download)
    elif args.dataset == "bar":
        paths = bar_train_paths(root_dir)
    else:
        paths = utkface_train_paths(root_dir, args.seed)
    print(f"{args.dataset}: {len(paths)} training images -> {mask_dir}")

    gradcam = GradCAM(args.device)
    metadata = []
    for idx, path in enumerate(paths):
        mask_path = os.path.join(mask_dir, f"{idx}.png")
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"Could not read {path}: {e}; writing an empty mask")
            Image.fromarray(np.zeros((224, 224), dtype=np.uint8)).save(mask_path)
            metadata.append((idx, path, mask_path, "empty"))
            continue

        heatmap = gradcam.heatmap(image)
        mask = largest_connected_component(heatmap >= args.threshold)
        Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        metadata.append((idx, path, mask_path, "generated" if mask.any() else "empty"))
        if idx % 500 == 0:
            print(f"  {idx}/{len(paths)}")

    with open(os.path.join(mask_dir, "mask_metadata.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "image_path", "mask_path", "status"])
        writer.writerows(metadata)
    print(f"Done. {sum(m[3] == 'empty' for m in metadata)} empty masks. Metadata: {mask_dir}/mask_metadata.csv")


if __name__ == "__main__":
    main()
