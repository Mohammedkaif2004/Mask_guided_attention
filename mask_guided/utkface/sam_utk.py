import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import logging
import re
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import csv

# Hardcoded variables
root_dir = 'data/UTKFace'
batch_size = 32
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epochs = 50
seed = 25
log_dir = 'outputs/utk_logs/utkface_erm_train_attention_25_opt_4.0'
masks_base_dir = 'outputs/utkface_masks'
train_mask_dir = os.path.join(masks_base_dir, 'train')
ckpt_path = 'checkpoints/sam_vit_h_4b8939.pth'  # SAM ViT-H checkpoint

def set_seed(seed=64):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

class UTKFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None, split='train'):
        self.root_dir = root_dir
        self.transform = transform
        self.split = split
        self.samples = []
        self.class_to_idx = {'male': 0, 'female': 1}
        self.race_to_idx = {'White': 0, 'Black': 1, 'Asian': 2, 'Indian': 3, 'Others': 4}
        self.n_classes = len(self.class_to_idx)
        
        image_count = 0
        for filename in sorted(os.listdir(root_dir)):  # sorted: same order (and same masks/splits) on every machine
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                match = re.match(r'(\d+)_(\d)_(\d)_.*\.jpg', filename, re.IGNORECASE)
                if match:
                    age, gender, race = map(int, match.groups())
                    if gender not in [0, 1] or race not in [0, 1, 2, 3, 4]:
                        continue
                    gender_str = 'male' if gender == 0 else 'female'
                    race_str = list(self.race_to_idx.keys())[race]
                    path = os.path.join(root_dir, filename)
                    try:
                        with Image.open(path) as img:
                            img.verify()
                        self.samples.append((path, self.class_to_idx[gender_str], race))
                        image_count += 1
                    except Exception:
                        continue

        logging.info(f"Loaded {image_count} valid images for {split} split.")
        
        random.seed(seed)
        random.shuffle(self.samples)
        total = len(self.samples)
        train_size = int(0.8 * total)
        val_size = int(0.1 * total)
        test_size = total - train_size - val_size
        if split == 'train':
            self.samples = self.samples[:train_size]
        elif split == 'val':
            self.samples = self.samples[train_size:train_size + val_size]
        else:
            self.samples = self.samples[train_size + val_size:]
        logging.info(f"After split, {split} set has {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, gender, race = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (224, 224), (0, 0, 0))
            gender, race = 0, 0
        
        if self.transform:
            img = self.transform(img)
        
        metadata = torch.tensor([gender, race], dtype=torch.long)
        return img, gender, metadata

    def get_n_classes(self):
        return self.n_classes

    def get_metadata_array(self):
        return torch.tensor([(s[1], s[2]) for s in self.samples], dtype=torch.long)

class TransformedUTKFaceDataset(Dataset):
    def __init__(self, dataset, is_train=False, mask_dir=None):
        self.dataset = dataset
        self.is_train = is_train
        self.mask_dir = mask_dir if is_train else None
        self.root_dir = dataset.root_dir

    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y, metadata = self.dataset[idx]
        if self.is_train and self.mask_dir:
            mask_path = os.path.join(self.mask_dir, f'{idx}.png')
            try:
                mask_pil = Image.open(mask_path).convert('L')
                if mask_pil.size != x.size:
                    mask_pil = Image.new('L', x.size, 0)  # Fallback: empty mask
            except (FileNotFoundError, Exception):
                mask_pil = Image.new('L', x.size, 0)  # Fallback: empty mask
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
        else:
            x = TF.resize(x, (224, 224))
            mask_pil = TF.resize(mask_pil, (224, 224), interpolation=TF.InterpolationMode.NEAREST)
        
        x = transforms.ToTensor()(x)
        x = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(x)
        mask = transforms.ToTensor()(mask_pil)
        mask = (mask > 0.5).float()
        
        return x, y, metadata, mask
    
    def get_n_classes(self):
        return self.dataset.n_classes
    
    def get_metadata_array(self):
        return self.dataset.get_metadata_array()

class CombinatorialGrouper:
    def __init__(self, dataset, groupby_fields=['gender', 'race']):
        self.groupby_fields = groupby_fields
        self.n_groups = 2 * 5
        self.groupby_field_indices = [0, 1]
        self.factors = torch.tensor([5, 1], dtype=torch.float)
        self.group_names = []
        for g in range(2):
            for r in range(5):
                gender_str = 'Male' if g == 0 else 'Female'
                race_str = ['White', 'Black', 'Asian', 'Indian', 'Others'][r]
                self.group_names.append(f'{gender_str}-{race_str}')

class ModifiedResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        try:
            base_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', weights='IMAGENET1K_V1')
        except Exception as e:
            logging.error(f"Error loading ResNet50: {e}")
            raise
        self.feature_extractor = nn.Sequential(*list(base_model.children())[:-2])
        self.avgpool = base_model.avgpool
        self.fc = nn.Linear(base_model.fc.in_features, num_classes)
        self.to(device)

    def forward(self, x, mask=None):
        features = self.feature_extractor(x)
        if mask is not None and torch.any(mask > 0):
            mask = F.interpolate(mask, size=features.shape[2:], mode='nearest')
            gamma = 4.0
            W = 1 + (gamma - 1) * mask
            pooled = (features * W).sum(dim=[2, 3]) / W.sum(dim=[2, 3])
        else:
            pooled = self.avgpool(features).flatten(1)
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
    y_pred, y_true, metadata, logits_all = [], [], [], []
    with torch.no_grad():
        for x, y, meta, _ in loader:
            x, y, meta = x.to(device, non_blocking=True), y.to(device, non_blocking=True), meta.to(device, non_blocking=True)
            logits = model(x, mask=None)
            y_pred.append(torch.argmax(logits, dim=1))
            y_true.append(y)
            metadata.append(meta)
            logits_all.append(F.softmax(logits, dim=1))
    
    y_pred = torch.cat(y_pred).cpu()
    y_true = torch.cat(y_true).cpu()
    metadata = torch.cat(metadata).cpu()
    probs = torch.cat(logits_all).cpu()
    factors = grouper.factors.clone().detach().to('cpu')
    
    correct = (y_pred == y_true)
    avg_acc = correct.float().mean().item()
    group_accs = []
    group_counts = []
    group_indices = (metadata[:, grouper.groupby_field_indices].float() @ factors).long()
    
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
    accuracy_parity = max(valid_group_accs) - min(valid_group_accs) if valid_group_accs else 0.0
    
    tpr = []
    fpr = []
    for g in range(grouper.n_groups):
        mask = (group_indices == g)
        if mask.sum() == 0:
            tpr.append(0.0)
            fpr.append(0.0)
            continue
        y_g = y_true[mask]
        pred_g = y_pred[mask]
        tp = ((pred_g == 1) & (y_g == 1)).float().sum()
        fn = ((pred_g == 0) & (y_g == 1)).float().sum()
        fp = ((pred_g == 1) & (y_g == 0)).float().sum()
        tn = ((pred_g == 0) & (y_g == 0)).float().sum()
        tpr_g = torch.div(tp, tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)
        fpr_g = torch.div(fp, fp + tn) if (fp + tn) > 0 else torch.tensor(0.0)
        tpr.append(tpr_g.item())
        fpr.append(fpr_g.item())
    valid_tpr = [t for t, c in zip(tpr, group_counts) if c > 0]
    valid_fpr = [f for f, c in zip(fpr, group_counts) if c > 0]
    eo_tpr = max(valid_tpr) - min(valid_tpr) if valid_tpr else 0.0
    eo_fpr = max(valid_fpr) - min(valid_fpr) if valid_fpr else 0.0
    equalized_odds = max(eo_tpr, eo_fpr)
    tprd = eo_tpr

    pos_rates = []
    for g in range(grouper.n_groups):
        mask = (group_indices == g)
        if mask.sum() == 0:
            pos_rates.append(0.0)
            continue
        pred_g = y_pred[mask]
        pos_rate = (pred_g == 1).float().mean().item()
        pos_rates.append(pos_rate)
    valid_pos_rates = [r for r, c in zip(pos_rates, group_counts) if c > 0]
    demographic_parity = max(valid_pos_rates) - min(valid_pos_rates) if valid_pos_rates else 0.0

    calibration_scores = []
    for g in range(grouper.n_groups):
        mask = (group_indices == g)
        if mask.sum() == 0:
            calibration_scores.append(0.0)
            continue
        probs_g = probs[mask][:, 1]
        y_g = y_true[mask]
        calib_score = torch.abs(probs_g - y_g.float()).mean().item()
        calibration_scores.append(calib_score)
    valid_calib = [c for c, count in zip(calibration_scores, group_counts) if count > 0]
    calibration = sum(valid_calib) / len(valid_calib) if valid_calib else 0.0

    return avg_acc, worst_group_acc, group_accs, grouper.group_names, group_counts, equalized_odds, demographic_parity, calibration, tprd, accuracy_parity

def precompute_masks(base_dataset, mask_dir, ckpt_path, root_dir):
    """Precompute face masks for training set using SAM and save metadata."""
    os.makedirs(mask_dir, exist_ok=True)
    metadata_file = os.path.join(mask_dir, 'mask_metadata.csv')
    metadata = []  # To store (index, image_path, mask_path, status) mappings
    logger = logging.getLogger('ERM')
    
    # Load SAM model (ViT-B as specified)
    sam = sam_model_registry['vit_h'](checkpoint=ckpt_path).to(device)
    mask_generator = SamAutomaticMaskGenerator(sam)
    
    logger.info("Starting mask precomputation for training set...")
    
    for idx in range(len(base_dataset)):
        # Get the image path from the dataset
        image_pth, _, _ = base_dataset.samples[idx]
        mask_pth = os.path.join(mask_dir, f'{idx}.png')
        logger.info(f"Processing image {idx}: {image_pth}")
        
        try:
            image = Image.open(image_pth).convert('RGB')
        except FileNotFoundError:
            logger.warning(f"Image not found: {image_pth}")
            empty_mask = np.zeros((224, 224), dtype=np.uint8)
            Image.fromarray(empty_mask).save(mask_pth)
            metadata.append((idx, image_pth, mask_pth, 'empty'))
            continue
        except Exception as e:
            logger.warning(f"Error loading image {image_pth}: {e}")
            empty_mask = np.zeros((224, 224), dtype=np.uint8)
            Image.fromarray(empty_mask).save(mask_pth)
            metadata.append((idx, image_pth, mask_pth, 'empty'))
            continue
        
        image_np = np.array(image)
        
        # Generate masks using SAM
        masks = mask_generator.generate(image_np)
        
        if masks:
            # Select the largest mask by area (assumed to be the face)
            largest_mask = max(masks, key=lambda m: m['area'])
            mask_np = largest_mask['segmentation']
            mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255)
            mask_img.save(mask_pth)
            metadata.append((idx, image_pth, mask_pth, 'generated'))
            logger.info(f"Saved mask for index {idx} at {mask_pth}")
        else:
            logger.warning(f"No masks generated for image {idx}")
            empty_mask = np.zeros(image_np.shape[:2], dtype=np.uint8)
            Image.fromarray(empty_mask).save(mask_pth)
            metadata.append((idx, image_pth, mask_pth, 'empty'))
    
    # Save metadata to CSV
    with open(metadata_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'image_path', 'mask_path', 'status'])
        writer.writerows(metadata)
    logger.info(f"Saved mask metadata to {metadata_file}")

def train_and_evaluate(dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir):
    logger = setup_logger(log_dir)
    model = ModifiedResNet(dataset.get_n_classes()).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_worst_group_acc = 0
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
        
        val_avg_acc, val_worst_group_acc, _, _, _, val_eo, val_dp, val_calib, val_tprd, val_ap = evaluate_model(model, dataset, val_loader, device, grouper)
        logger.info(f"Epoch {epoch+1}/{epochs}: Val Avg Acc = {val_avg_acc:.4f}, Worst-Group Acc = {val_worst_group_acc:.4f}, EO = {val_eo:.4f}, DP = {val_dp:.4f}, Calibration = {val_calib:.4f}, TPRD = {val_tprd:.4f}, AP = {val_ap:.4f}")
        
        if val_worst_group_acc > best_worst_group_acc:
            best_worst_group_acc = val_worst_group_acc
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best worst-group acc: {best_worst_group_acc:.4f}")
    
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    avg_acc, worst_group_acc, group_accs, group_names, group_counts, equalized_odds, demographic_parity, calibration, tprd, accuracy_parity = evaluate_model(model, dataset, test_loader, device, grouper)
    
    with open(os.path.join(log_dir, 'test_results.txt'), 'w') as f:
        f.write(f"ERM with Train-Only Attention on UTKFace: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}, EO = {equalized_odds:.4f}, DP = {demographic_parity:.4f}, Calibration = {calibration:.4f}, TPRD = {tprd:.4f}, AP = {accuracy_parity:.4f}\n")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            f.write(f"  {name}: Acc = {acc:.4f}, Samples = {count}\n")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts, equalized_odds, demographic_parity, calibration, tprd, accuracy_parity

def main():
    set_seed(seed)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    try:
        train_base = UTKFaceDataset(root_dir, transform=None, split='train')
        val_base = UTKFaceDataset(root_dir, transform=None, split='val')
        test_base = UTKFaceDataset(root_dir, transform=None, split='test')
    except Exception as e:
        logging.error(f"Dataset loading failed: {e}")
        raise
    
    if not (os.path.isdir(train_mask_dir) and any(n.endswith('.png') for n in os.listdir(train_mask_dir))):  # also regenerate if the folder exists but is empty
        precompute_masks(train_base, train_mask_dir, ckpt_path, root_dir)
    
    train_dataset = TransformedUTKFaceDataset(train_base, is_train=True, mask_dir=train_mask_dir)
    val_dataset = TransformedUTKFaceDataset(val_base, is_train=False)
    test_dataset = TransformedUTKFaceDataset(test_base, is_train=False)
    
    dataset_obj = type('Dataset', (), {'get_n_classes': lambda: train_base.n_classes})
    grouper = CombinatorialGrouper(dataset_obj, ['gender', 'race'])
    
    try:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    except Exception as e:
        logging.error(f"Error setting up DataLoader: {e}")
        raise
    
    try:
        avg_acc, worst_group_acc, group_accs, group_names, group_counts, equalized_odds, demographic_parity, calibration, tprd, accuracy_parity = train_and_evaluate(
            dataset_obj, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir
        )
        
        print(f"ERM with Train-Only Attention on UTKFace: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}, EO = {equalized_odds:.4f}, DP = {demographic_parity:.4f}, Calibration = {calibration:.4f}, TPRD = {tprd:.4f}, AP = {accuracy_parity:.4f}")
        print("Per-Group Accuracies:")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            print(f"  {name}: Acc = {acc:.4f}, Samples = {count}")
    except Exception as e:
        logging.error(f"Training failed: {e}")
        raise

if __name__ == '__main__':
    main()