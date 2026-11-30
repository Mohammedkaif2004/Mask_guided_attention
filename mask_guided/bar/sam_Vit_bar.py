import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from transformers import ViTModel, ViTConfig
from PIL import Image, ImageDraw, ImageFilter
import logging
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# Hardcoded variables
root_dir = 'data/BAR'
batch_size = 256
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epochs = 100
seed = 42
log_dir = 'outputs/bar_logs/erm_logs_with_train_attention_vit_42_3'
masks_base_dir = 'outputs/bar_masks'
train_mask_dir = os.path.join(masks_base_dir, 'train')
vis_dir = os.path.join(masks_base_dir, 'train_visualizations')
ckpt_path = 'checkpoints/sam_vit_h_4b8939.pth'  # Path to SAM checkpoint
num_workers = 4

def set_seed(seed=42):
    """Set random seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    """Initialize DataLoader worker seeds for consistent data loading."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

class FlatBARImageFolder(Dataset):
    """Custom dataset for BAR dataset, loading images from a flat directory."""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {'climbing': 0, 'diving': 1, 'fishing': 2, 'racing': 3, 'throwing': 4, 'pole vaulting': 5}
        self.n_classes = len(self.class_to_idx)

        for filename in sorted(os.listdir(root_dir)):  # sorted: same order (and same masks/splits) on every machine
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                class_name = filename.split('_')[0].lower()
                if class_name == 'pole':
                    class_name = 'pole vaulting'
                if class_name in self.class_to_idx:
                    path = os.path.join(root_dir, filename)
                    # Validate file accessibility
                    try:
                        with Image.open(path) as img:
                            img.verify()  # Verify image integrity
                        self.samples.append((path, self.class_to_idx[class_name]))
                    except (OSError, Exception) as e:
                        logging.warning(f"Skipping invalid image file {path}: {e}")

        if not self.samples:
            raise FileNotFoundError(f"No valid image files found in {root_dir} with expected class prefixes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            path, target = self.samples[idx]
            sample = Image.open(path).convert('RGB')
            if self.transform:
                sample = self.transform(sample)
            metadata = torch.tensor([target], dtype=torch.long)
            return sample, target, metadata
        except (OSError, Exception) as e:
            logging.error(f"Error loading image at index {idx}, path {path}: {e}")
            # Return a dummy image and metadata to avoid crashing
            dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
            return dummy_image, target, torch.tensor([target], dtype=torch.long)

class BARRawDataset:
    """BAR dataset wrapper to handle train and test splits."""
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.n_classes = 6
        self.metadata_fields = ['class_group']
        self.metadata_map = {'class_group': ["Climbing", "Diving", "Fishing", "Racing", "Throwing", "Pole vaulting"]}

    def get_subset(self, split):
        if split == "train":
            dir_name = "train"
        elif split == "test":
            dir_name = "test"
        else:
            raise ValueError(f"Invalid split: {split}. Must be 'train' or 'test'.")
        subset_dir = os.path.join(self.root_dir, dir_name)
        if not os.path.exists(subset_dir):
            raise FileNotFoundError(f"Directory {subset_dir} does not exist.")
        subset = FlatBARImageFolder(subset_dir)
        targets = [s[1] for s in subset.samples]
        subset.metadata_array = torch.tensor(targets).unsqueeze(1)
        subset.n_classes = self.n_classes
        return subset

class TransformedDataset(Dataset):
    """Custom dataset to apply transformations and load masks for training."""
    def __init__(self, dataset, root_dir, is_train=False, mask_dir=None, vis_dir=None):
        """Initialize with BAR dataset, root directory, training flag, mask directory, and visualization directory."""
        self.dataset = dataset
        self.is_train = is_train
        self.mask_dir = mask_dir if is_train else None
        self.vis_dir = vis_dir if is_train else None
        self.root = root_dir
        if self.vis_dir:
            os.makedirs(self.vis_dir, exist_ok=True)

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        try:
            x, y, metadata = self.dataset[idx]
            # Check if x is a PIL Image
            if not isinstance(x, Image.Image):
                logging.error(f"Invalid image at index {idx}: got {type(x)} instead of PIL Image")
                x = Image.new('RGB', (224, 224), (0, 0, 0))  # Fallback to dummy image
                y = 0  # Default label
                metadata = torch.tensor([0], dtype=torch.long)

            if self.is_train and self.mask_dir:
                mask_path = os.path.join(self.mask_dir, f'{idx}.png')
                try:
                    mask_pil = Image.open(mask_path).convert('L')
                except FileNotFoundError:
                    mask_pil = Image.new('L', x.size, 0)
            else:
                mask_pil = Image.new('L', x.size, 0)

            if self.is_train:
                angle = random.uniform(-15, 15)
                x = TF.rotate(x, angle)
                mask_pil = TF.rotate(mask_pil, angle)

                if random.random() > 0.5:
                    x = TF.hflip(x)
                    mask_pil = TF.hflip(mask_pil)

                x = TF.resize(x, (256, 256))
                mask_pil = TF.resize(mask_pil, (256, 256), interpolation=TF.InterpolationMode.NEAREST)

                i, j, h, w = transforms.RandomCrop.get_params(x, output_size=(224, 224))
                x = TF.crop(x, i, j, h, w)
                mask_pil = TF.crop(mask_pil, i, j, h, w)

                brightness_factor = random.uniform(0.8, 1.2)
                contrast_factor = random.uniform(0.8, 1.2)
                saturation_factor = random.uniform(0.8, 1.2)
                x = TF.adjust_brightness(x, brightness_factor)
                x = TF.adjust_contrast(x, contrast_factor)
                x = TF.adjust_saturation(x, saturation_factor)

                if self.vis_dir:
                    try:
                        mask_np = np.array(mask_pil) > 128
                        mask_pil_vis = Image.fromarray((mask_np * 128).astype(np.uint8)).convert('RGBA')
                        mask_pil_vis.putalpha(128)

                        draw = ImageDraw.Draw(mask_pil_vis)
                        contours = Image.fromarray(mask_np.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)
                        contours_np = np.array(contours)
                        boundary_pixels = np.where(contours_np > 0)
                        for y_coord, x_coord in zip(boundary_pixels[0], boundary_pixels[1]):
                            draw.point((x_coord, y_coord), fill=(255, 0, 0, 255))

                        x_vis = x.copy().convert('RGBA')
                        x_vis = Image.alpha_composite(x_vis, mask_pil_vis)
                        x_vis = x_vis.convert('RGB')
                        x_vis.save(os.path.join(self.vis_dir, f'{idx}_vis.png'))
                    except Exception as e:
                        logging.error(f"Error saving visualization for index {idx}: {e}")

            else:
                x = TF.resize(x, (224, 224))
                mask_pil = TF.resize(mask_pil, (224, 224), interpolation=TF.InterpolationMode.NEAREST)

            x = transforms.ToTensor()(x)
            x = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(x)
            mask = transforms.ToTensor()(mask_pil)
            mask = (mask > 0.5).float()

            return x, y, metadata, mask
        except Exception as e:
            logging.error(f"Error in TransformedDataset.__getitem__ for index {idx}: {e}")
            # Return dummy data to prevent DataLoader from crashing
            dummy_image = torch.zeros((3, 224, 224), dtype=torch.float32)
            dummy_mask = torch.zeros((1, 224, 224), dtype=torch.float32)
            return dummy_image, 0, torch.tensor([0], dtype=torch.long), dummy_mask

    @property
    def n_classes(self):
        return self.dataset.n_classes
    
    @property
    def metadata_array(self):
        return self.dataset.metadata_array

class CombinatorialGrouper:
    def __init__(self, dataset, groupby_fields):
        self.n_groups = dataset.n_classes
        self.groupby_field_indices = [0]
        self.factors = torch.tensor([1.0])

class ModifiedViT(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Load pretrained ViT model
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224')
        self.fc = nn.Linear(self.vit.config.hidden_size, num_classes)  # ViT hidden size is 768
        self.to(device)

    def forward(self, x, mask=None):
        # ViT expects pixel values in [0, 1], but input is already normalized
        # Pass through ViT model
        outputs = self.vit(pixel_values=x)
        features = outputs.last_hidden_state  # (B, seq_len, hidden_size), seq_len=197 (196 patches + 1 CLS token)

        if mask is not None and torch.any(mask > 0):  # Apply attention if mask is non-zero
            # Resize mask to match ViT patch size (14x14 for 224x224 input with 16x16 patches)
            mask = F.interpolate(mask, size=(14, 14), mode='nearest')  # (B, 1, 14, 14)
            mask = mask.flatten(2)  # (B, 1, 196)
            gamma = 3.0  # Weight multiplier for target pixels
            W = 1 + (gamma - 1) * mask  # Weight map: gamma inside target, 1 outside
            # Apply attention to patch embeddings (exclude CLS token)
            patch_features = features[:, 1:, :]  # (B, 196, hidden_size)
            pooled = (patch_features * W).sum(dim=1) / W.sum(dim=1)  # (B, hidden_size)
        else:
            # Use CLS token for classification
            pooled = features[:, 0, :]  # (B, hidden_size)

        return self.fc(pooled)

def setup_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('ERM')
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(os.path.join(log_dir, 'erm_training.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger

def evaluate_model(model, dataset, loader, device, grouper):
    model.eval()
    y_pred, y_true, metadata = [], [], []
    with torch.no_grad():
        for x, y, meta, _ in loader:
            x, y, meta = x.to(device, non_blocking=True), y.to(device, non_blocking=True), meta.to(device, non_blocking=True)
            logits = model(x, mask=None)
            y_pred.append(torch.argmax(logits, dim=1))
            y_true.append(y)
            metadata.append(meta)
    
    y_pred = torch.cat(y_pred).cpu()
    y_true = torch.cat(y_true).cpu()
    metadata = torch.cat(metadata).cpu()
    factors = torch.tensor(grouper.factors, dtype=torch.float, device='cpu')
    group_indices = (metadata[:, grouper.groupby_field_indices].float() @ factors).long()
    
    correct = (y_pred == y_true)
    avg_acc = correct.float().mean().item()
    group_accs = []
    group_counts = []
    group_names = ["Climbing", "Diving", "Fishing", "Racing", "Throwing", "Pole vaulting"]
    for g in range(grouper.n_groups):
        mask = (group_indices == g)
        count = mask.sum().item()
        group_counts.append(count)
        if count > 0:
            group_acc = correct[mask].float().mean().item()
        else:
            group_acc = 0.0
        group_accs.append(group_acc)
    
    valid_group_accs = [acc for acc, count in zip(group_accs, group_counts) if count > 0]
    worst_group_acc = min(valid_group_accs) if valid_group_accs else 0.0
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def train_and_evaluate(dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir):
    logger = setup_logger(log_dir)
    model = ModifiedViT(dataset.n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_avg_acc = 0
    best_model_path = os.path.join(log_dir, 'best_model.pth')
    torch.save(model.state_dict(), best_model_path)
    
    for epoch in range(epochs):
        model.train()
        for x, y, _, mask in train_loader:
            x, y, mask = x.to(device, non_blocking=True), y.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        val_avg_acc, val_worst_group_acc, _, _, _ = evaluate_model(model, dataset, val_loader, device, grouper)
        logger.info(f"Epoch {epoch+1}/{epochs}: Val Avg Acc = {val_avg_acc:.4f}, Worst-Group Acc = {val_worst_group_acc:.4f}")
        
        if val_avg_acc > best_avg_acc:
            best_avg_acc = val_avg_acc
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best average acc: {best_avg_acc:.4f}")
    
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = evaluate_model(model, dataset, test_loader, device, grouper)
    
    with open(os.path.join(log_dir, 'test_results.txt'), 'w') as f:
        f.write(f"ERM with Train-Only Attention: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}\n")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            f.write(f"  {name}: Acc = {acc:.4f}, Samples = {count}\n")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def precompute_masks(base_dataset, mask_dir, ckpt_path, root_dir):
    os.makedirs(mask_dir, exist_ok=True)
    sam = sam_model_registry['vit_h'](checkpoint=ckpt_path).to(device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    
    for idx in range(len(base_dataset)):
        path, _ = base_dataset.samples[idx]
        image_pth = path
        print(f"Processing image {idx}: {image_pth}")
        try:
            image = Image.open(image_pth).convert('RGB')
        except FileNotFoundError:
            print(f"Image not found: {image_pth}")
            empty_mask = np.zeros((224, 224), dtype=np.uint8)
            Image.fromarray(empty_mask).save(os.path.join(mask_dir, f'{idx}.png'))
            continue
        image_np = np.array(image)
        
        masks = mask_generator.generate(image_np)
        
        if masks:
            largest_mask = max(masks, key=lambda m: m['area'])
            mask_np = largest_mask['segmentation']
            mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255)
            mask_img.save(os.path.join(mask_dir, f'{idx}.png'))
        else:
            print(f"No masks generated for image {idx}")
            empty_mask = np.zeros(image_np.shape[:2], dtype=np.uint8)
            Image.fromarray(empty_mask).save(os.path.join(mask_dir, f'{idx}.png'))

def main():
    set_seed(seed)
    
    if not os.path.exists(os.path.join(root_dir, 'train')) or not os.path.exists(os.path.join(root_dir, 'test')):
        print(f"Error: BAR dataset not found in {root_dir}. Ensure 'train' and 'test' folders exist.")
        return
    
    dataset = BARRawDataset(root_dir)
    grouper = CombinatorialGrouper(dataset, ['class_group'])
    
    if not (os.path.isdir(train_mask_dir) and any(n.endswith('.png') for n in os.listdir(train_mask_dir))):  # also regenerate if the folder exists but is empty
        print("Precomputing masks for training set using SAM...")
        base_subset = dataset.get_subset("train")
        precompute_masks(base_subset, train_mask_dir, ckpt_path, root_dir)
    
    train_dataset = TransformedDataset(dataset.get_subset("train"), root_dir=root_dir, is_train=True, mask_dir=train_mask_dir, vis_dir=vis_dir)
    test_full_dataset = TransformedDataset(dataset.get_subset("test"), root_dir=root_dir, is_train=False, mask_dir=None)
    
    test_size = len(test_full_dataset)
    val_size = test_size // 2
    test_size = test_size - val_size
    val_dataset, test_dataset = torch.utils.data.random_split(test_full_dataset, [val_size, test_size], generator=torch.Generator().manual_seed(seed))
    
    val_dataset.metadata_array = test_full_dataset.metadata_array[val_dataset.indices]
    test_dataset.metadata_array = test_full_dataset.metadata_array[test_dataset.indices]
    val_dataset.n_classes = test_full_dataset.n_classes
    test_dataset.n_classes = test_full_dataset.n_classes
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = train_and_evaluate(
        dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir
    )
    
    print(f"ERM with Train-Only Attention: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}")
    for name, acc, count in zip(group_names, group_accs, group_counts):
        print(f"  {name}: Acc = {acc:.4f}, Samples = {count}")

if __name__ == '__main__':
    main()