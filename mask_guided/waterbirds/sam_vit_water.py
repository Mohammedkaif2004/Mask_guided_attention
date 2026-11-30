import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from wilds import get_dataset
from wilds.common.data_loaders import get_train_loader, get_eval_loader
from wilds.common.grouper import CombinatorialGrouper
from torchvision import transforms
import torchvision.transforms.functional as TF
from transformers import ViTModel, ViTConfig
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFilter
import logging
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

def set_seed(seed=77):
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

class TransformedDataset(Dataset):
    """Custom dataset to apply transformations and load masks for training."""
    def __init__(self, dataset, root_dir, is_train=False, mask_dir=None, vis_dir=None):
        """Initialize with WILDS dataset, root directory, training flag, mask directory, and visualization directory."""
        self.dataset = dataset
        self.is_train = is_train
        self.mask_dir = mask_dir if is_train else None  # Masks only for training
        self.vis_dir = vis_dir if is_train else None  # Visualizations only for training
        self.root = root_dir  # Use provided root_dir
        if self.vis_dir:
            os.makedirs(self.vis_dir, exist_ok=True)

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """Get a sample with image, label, metadata, and mask, and save visualization."""
        x, y, metadata = self.dataset[idx]  # x is PIL Image
        if self.is_train and self.mask_dir:
            mask_path = os.path.join(self.mask_dir, f'{idx}.png')
            try:
                mask_pil = Image.open(mask_path).convert('L')
            except FileNotFoundError:
                mask_pil = Image.new('L', x.size, 0)  # Fallback: empty mask
        else:
            mask_pil = Image.new('L', x.size, 0)  # No mask for val/test

        # Apply geometric transformations synchronously for training
        if self.is_train:
            # Random rotation between -15 and 15 degrees
            angle = random.uniform(-15, 15)
            x = TF.rotate(x, angle)
            mask_pil = TF.rotate(mask_pil, angle)

            # Random horizontal flip with 50% probability
            if random.random() > 0.5:
                x = TF.hflip(x)
                mask_pil = TF.hflip(mask_pil)

            # Resize to 224x224 (ViT expects 224x224)
            x = TF.resize(x, (224, 224))
            mask_pil = TF.resize(mask_pil, (224, 224), interpolation=TF.InterpolationMode.NEAREST)

            # Random crop to 224x224
            i, j, h, w = transforms.RandomCrop.get_params(x, output_size=(224, 224))
            x = TF.crop(x, i, j, h, w)
            mask_pil = TF.crop(mask_pil, i, j, h, w)

            # Apply color jitter to image only
            brightness_factor = random.uniform(0.8, 1.2)
            contrast_factor = random.uniform(0.8, 1.2)
            saturation_factor = random.uniform(0.8, 1.2)
            x = TF.adjust_brightness(x, brightness_factor)
            x = TF.adjust_contrast(x, contrast_factor)
            x = TF.adjust_saturation(x, saturation_factor)

            # Save visualization with mask overlay and boundaries
            if self.vis_dir:
                try:
                    # Convert mask to numpy for contour detection
                    mask_np = np.array(mask_pil) > 128  # Binarize
                    mask_pil_vis = Image.fromarray((mask_np * 128).astype(np.uint8)).convert('RGBA')  # Semi-transparent mask
                    mask_pil_vis.putalpha(128)  # 50% opacity

                    # Draw boundaries
                    draw = ImageDraw.Draw(mask_pil_vis)
                    contours = Image.fromarray(mask_np.astype(np.uint8) * 255).filter(ImageFilter.FIND_EDGES)
                    contours_np = np.array(contours)
                    boundary_pixels = np.where(contours_np > 0)
                    for y_coord, x_coord in zip(boundary_pixels[0], boundary_pixels[1]):  # don't shadow image x / label y
                        draw.point((x_coord, y_coord), fill=(255, 0, 0, 255))  # Red boundaries

                    # Overlay mask on image
                    x_vis = x.copy().convert('RGBA')
                    x_vis = Image.alpha_composite(x_vis, mask_pil_vis)
                    x_vis = x_vis.convert('RGB')
                    x_vis.save(os.path.join(self.vis_dir, f'{idx}_vis.png'))
                except Exception as e:
                    print(f"Error saving visualization for index {idx}: {e}")
        else:
            # For validation/test: resize to 224x224
            x = TF.resize(x, (224, 224))
            mask_pil = TF.resize(mask_pil, (224, 224), interpolation=TF.InterpolationMode.NEAREST)

        # Convert image to tensor and normalize
        x = transforms.ToTensor()(x)
        x = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(x)

        # Convert mask to tensor and binarize
        mask = transforms.ToTensor()(mask_pil)
        mask = (mask > 0.5).float()  # (1, H, W)

        return x, y, metadata, mask
    
    @property
    def n_classes(self):
        """Return the number of classes in the dataset."""
        return self.dataset.n_classes
    
    @property
    def collate(self):
        """Return the dataset's collate function."""
        return self.dataset.collate
    
    @property
    def metadata_array(self):
        """Return the dataset's metadata array."""
        return self.dataset.metadata_array

class ModifiedViT(nn.Module):
    """Vision Transformer with modified final layer and mask-based attention for training."""
    def __init__(self, num_classes):
        """Initialize with number of classes, load pretrained ViT."""
        super().__init__()
        # Load pretrained ViT model
        self.vit = ViTModel.from_pretrained('google/vit-base-patch16-224')
        self.fc = nn.Linear(self.vit.config.hidden_size, num_classes)  # ViT hidden size is 768
        self.to('cuda')  # Change to self.to('cpu') for CPU-only

    def forward(self, x, mask=None):
        """Forward pass with optional mask-based attention for training."""
        # ViT expects pixel values in [0, 1], but input is already normalized
        # Pass through ViT model
        outputs = self.vit(pixel_values=x)
        features = outputs.last_hidden_state  # (B, seq_len, hidden_size), seq_len=197 (196 patches + 1 CLS token)

        if mask is not None and torch.any(mask > 0):  # Apply attention if mask is non-zero
            # Resize mask to match ViT patch size (14x14 for 224x224 input with 16x16 patches)
            mask = F.interpolate(mask, size=(14, 14), mode='nearest')  # (B, 1, 14, 14)
            mask = mask.flatten(2)  # (B, 1, 196)
            gamma = 3.0  # Weight multiplier for bird pixels
            W = 1 + (gamma - 1) * mask  # Weight map: gamma inside bird, 1 outside
            # Apply attention to patch embeddings (exclude CLS token)
            patch_features = features[:, 1:, :]  # (B, 196, hidden_size)
            pooled = (patch_features * W).sum(dim=1) / W.sum(dim=1)  # (B, hidden_size)
        else:
            # Use CLS token for classification
            pooled = features[:, 0, :]  # (B, hidden_size)

        return self.fc(pooled)

def setup_logger(log_dir):
    """Set up logging to file and console."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('ERM')
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(os.path.join(log_dir, 'erm_training.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())
    return logger

def evaluate_model(model, dataset, loader, device, grouper):
    """Evaluate model on validation/test set without masks."""
    model.eval()
    y_pred, y_true, metadata = [], [], []
    with torch.no_grad():
        for x, y, meta, _ in loader:  # Ignore mask
            x, y, meta = x.to(device), y.to(device), meta.to(device)
            logits = model(x, mask=None)  # No attention
            y_pred.append(torch.argmax(logits, dim=1))
            y_true.append(y)
            metadata.append(meta)
    
    y_pred = torch.cat(y_pred).cpu()
    y_true = torch.cat(y_true).cpu()
    metadata = torch.cat(metadata).cpu()
    # Convert grouper.factors to tensor safely
    factors = grouper.factors
    if isinstance(factors, torch.Tensor):
        factors = factors.detach().clone().to(dtype=torch.float, device='cpu')
    else:
        factors = torch.tensor(factors, dtype=torch.float, device='cpu')
    group_indices = (metadata[:, grouper.groupby_field_indices].float() @ factors).long()
    
    results = dataset.eval(y_pred, y_true, metadata)
    avg_acc = results[0].get('adj_acc_avg', 0.0)
    worst_group_acc = results[0].get('acc_wg', 0.0)
    group_accs = [
        results[0].get('acc_y:landbird_background:land', 0.0),
        results[0].get('acc_y:landbird_background:water', 0.0),
        results[0].get('acc_y:waterbird_background:land', 0.0),
        results[0].get('acc_y:waterbird_background:water', 0.0)
    ]
    group_names = [
        'landbird, land bg',
        'landbird, water bg',
        'waterbird, land bg',
        'waterbird, water bg'
    ]
    group_counts = [(group_indices == g).sum().item() for g in range(grouper.n_groups)]
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def train_and_evaluate(dataset, train_loader, val_loader, test_loader, grouper, epochs=100, device='cuda', log_dir='logs'):
    """Train with mask-based attention, evaluate without masks."""
    logger = setup_logger(log_dir)
    
    model = ModifiedViT(dataset.n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_worst_group_acc = 0
    best_model_path = os.path.join(log_dir, 'best_model.pth')
    torch.save(model.state_dict(), best_model_path)
    
    for epoch in range(epochs):
        model.train()
        for x, y, _, mask in train_loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad()
            logits = model(x, mask)  # Use attention for training
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        val_avg_acc, val_worst_group_acc, _, _, _ = evaluate_model(model, dataset, val_loader, device, grouper)
        logger.info(f"Epoch {epoch+1}/{epochs}: Val Avg Acc = {val_avg_acc:.4f}, Worst-Group Acc = {val_worst_group_acc:.4f}")
        
        if val_worst_group_acc > best_worst_group_acc:
            best_worst_group_acc = val_worst_group_acc
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best worst-group acc: {best_worst_group_acc:.4f}")
    
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = evaluate_model(model, dataset, test_loader, device, grouper)
    
    with open(os.path.join(log_dir, 'test_results.txt'), 'w') as f:
        f.write(f"ERM with Train-Only Attention: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}\n")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            f.write(f"  {name}: Acc = {acc:.4f}, Samples = {count}\n")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def precompute_masks(base_dataset, mask_dir, ckpt_path, root_dir):
    """Precompute bird masks for training set using SAM."""
    os.makedirs(mask_dir, exist_ok=True)
    # Load SAM model (ViT-H by default)
    sam = sam_model_registry['vit_h'](checkpoint=ckpt_path).to('cuda')  # Change to .to('cpu') for CPU-only
    mask_generator = SamAutomaticMaskGenerator(sam)
    
    # Access the underlying full dataset and subset indices
    full_dataset = base_dataset.dataset  # Get the full Waterbirds dataset
    subset_indices = base_dataset.indices  # Get the indices for the training subset
    
    for idx in range(len(base_dataset)):
        # Get the file path from the full dataset using the subset index
        subset_idx = subset_indices[idx]
        relative_path = full_dataset._input_array[subset_idx]  # Access the file path
        image_pth = os.path.join(root_dir, 'waterbirds_v1.0', relative_path)  # Use provided root_dir
        print(f"Processing image {idx}: {image_pth}")  # Debug print
        try:
            image = Image.open(image_pth).convert('RGB')
        except FileNotFoundError:
            print(f"Image not found: {image_pth}")
            empty_mask = np.zeros((224, 224), dtype=np.uint8)
            Image.fromarray(empty_mask).save(os.path.join(mask_dir, f'{idx}.png'))
            continue
        image_np = np.array(image)
        
        # Generate masks using SAM
        masks = mask_generator.generate(image_np)
        
        if masks:
            # Select the largest mask by area (assumed to be the bird)
            largest_mask = max(masks, key=lambda m: m['area'])
            mask_np = largest_mask['segmentation']
            mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255)
            mask_img.save(os.path.join(mask_dir, f'{idx}.png'))
        else:
            print(f"No masks generated for image {idx}")
            empty_mask = np.zeros(image_np.shape[:2], dtype=np.uint8)
            Image.fromarray(empty_mask).save(os.path.join(mask_dir, f'{idx}.png'))

def main():
    """Main function to set up and run the training pipeline."""
    set_seed(77)
    
    # Define paths
    root_dir = 'data'
    log_dir = 'outputs/water_bird_logs/waterbirds_erm_train_attention_vit_77_3'
    masks_base_dir = 'outputs/waterbirds_masks'
    train_mask_dir = os.path.join(masks_base_dir, 'train')
    vis_dir = os.path.join(masks_base_dir, 'train_visualizations')
    ckpt_path = 'checkpoints/sam_vit_h_4b8939.pth'  # Path to SAM checkpoint
    
    # Load Waterbirds dataset
    dataset = get_dataset(dataset="waterbirds", root_dir=root_dir, download=True)
    grouper = CombinatorialGrouper(dataset, ['y', 'background'])
    
    # Precompute masks for training set
    if not (os.path.isdir(train_mask_dir) and any(n.endswith('.png') for n in os.listdir(train_mask_dir))):  # also regenerate if the folder exists but is empty
        print("Precomputing masks for training set using SAM...")
        base_subset = dataset.get_subset("train")
        precompute_masks(base_subset, train_mask_dir, ckpt_path, root_dir)
    
    # Create transformed datasets, passing root_dir and vis_dir
    train_dataset = TransformedDataset(dataset.get_subset("train"), root_dir=root_dir, is_train=True, mask_dir=train_mask_dir, vis_dir=vis_dir)
    val_dataset = TransformedDataset(dataset.get_subset("val"), root_dir=root_dir, is_train=False, mask_dir=None)
    test_dataset = TransformedDataset(dataset.get_subset("test"), root_dir=root_dir, is_train=False, mask_dir=None)
    
    # Create data loaders
    train_loader = get_train_loader('standard', train_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    val_loader = get_eval_loader('standard', val_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    test_loader = get_eval_loader('standard', test_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    
    # Train and evaluate the model
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = train_and_evaluate(
        dataset, train_loader, val_loader, test_loader, grouper, epochs=100, device='cuda', log_dir=log_dir  # Change to device='cpu' for CPU-only
    )
    
    # Print final results
    print(f"ERM with Train-Only Attention: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}")
    for name, acc, count in zip(group_names, group_accs, group_counts):
        print(f"  {name}: Acc = {acc:.4f}, Samples = {count}")

if __name__ == '__main__':
    main()