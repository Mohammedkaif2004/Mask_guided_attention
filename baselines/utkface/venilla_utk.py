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

# Hardcoded variables
root_dir = 'data/UTKFace'  # Path to UTKFace dataset
batch_size = 128
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epochs = 50  # Fewer epochs due to smaller dataset
seed = 42
log_dir = 'outputs/utk_logs/utkface_erm_42'

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def worker_init_fn(worker_id):
    """Initialize DataLoader worker seeds."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

class UTKFaceDataset(Dataset):
    """Custom dataset for UTKFace, parsing labels from filenames."""
    def __init__(self, root_dir, transform=None, split='train'):
        self.root_dir = root_dir
        self.transform = transform
        self.split = split
        self.samples = []
        self.class_to_idx = {'male': 0, 'female': 1}
        self.race_to_idx = {'White': 0, 'Black': 1, 'Asian': 2, 'Indian': 3, 'Others': 4}
        self.age_groups = [(0, 12), (13, 19), (20, 59), (60, 116)]
        self.age_group_names = ['0-12', '13-19', '20-59', '60+']
        self.n_classes = len(self.class_to_idx)  # Gender classification (2 classes)
        
        # Load and parse filenames
        for filename in sorted(os.listdir(root_dir)):  # sorted: same order (and same masks/splits) on every machine
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                match = re.match(r'(\d+)_(\d)_(\d)_.*\.jpg', filename)
                if match:
                    age, gender, race = map(int, match.groups())
                    if gender not in [0, 1] or race not in [0, 1, 2, 3, 4]:
                        continue
                    gender_str = 'male' if gender == 0 else 'female'
                    race_str = list(self.race_to_idx.keys())[race]
                    age_group = next(i for i, (start, end) in enumerate(self.age_groups) if start <= age <= end)
                    path = os.path.join(root_dir, filename)
                    try:
                        with Image.open(path) as img:
                            img.verify()
                        self.samples.append((path, self.class_to_idx[gender_str], race, age_group))
                    except Exception as e:
                        logging.warning(f"Skipping invalid image file {path}: {e}")

        if not self.samples:
            raise FileNotFoundError(f"No valid image files found in {root_dir}.")
        
        # Split dataset
        random.seed(seed)
        random.shuffle(self.samples)
        total = len(self.samples)
        train_size = int(0.8 * total)
        val_size = int(0.1 * total)
        if split == 'train':
            self.samples = self.samples[:train_size]
        elif split == 'val':
            self.samples = self.samples[train_size:train_size + val_size]
        else:  # test
            self.samples = self.samples[train_size + val_size:]

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, gender, race, age_group = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            logging.error(f"Error loading image {path}: {e}")
            img = Image.new('RGB', (224, 224), (0, 0, 0))
            gender, race, age_group = 0, 0, 0
        
        if self.transform:
            img = self.transform(img)
        
        metadata = torch.tensor([gender, race, age_group], dtype=torch.long)
        return img, gender, metadata

    @property
    def n_classes(self):
        return len(self.class_to_idx)
    
    @property
    def metadata_array(self):
        return torch.tensor([(s[1], s[2], s[3]) for s in self.samples], dtype=torch.long)

class TransformedUTKFaceDataset(Dataset):
    """Apply transformations to UTKFace dataset."""
    def __init__(self, dataset, is_train=False):
        self.dataset = dataset
        self.is_train = is_train
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y, metadata = self.dataset[idx]
        if self.is_train:
            # Geometric augmentations
            angle = random.uniform(-15, 15)
            x = TF.rotate(x, angle)
            if random.random() > 0.5:
                x = TF.hflip(x)
            x = TF.resize(x, (256, 256))
            i, j, h, w = transforms.RandomCrop.get_params(x, output_size=(224, 224))
            x = TF.crop(x, i, j, h, w)
            # Color jitter
            brightness_factor = random.uniform(0.8, 1.2)
            contrast_factor = random.uniform(0.8, 1.2)
            saturation_factor = random.uniform(0.8, 1.2)
            x = TF.adjust_brightness(x, brightness_factor)
            x = TF.adjust_contrast(x, contrast_factor)
            x = TF.adjust_saturation(x, saturation_factor)
        else:
            x = TF.resize(x, (224, 224))
        
        x = transforms.ToTensor()(x)
        x = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(x)
        return x, y, metadata
    
    @property
    def n_classes(self):
        return self.dataset.n_classes
    
    @property
    def metadata_array(self):
        return self.dataset.metadata_array

class CombinatorialGrouper:
    """Group by combinations of gender, race, and age group."""
    def __init__(self, dataset, groupby_fields=['gender', 'race', 'age_group']):
        self.groupby_fields = groupby_fields
        self.n_groups = 2 * 5 * 4  # gender (2) x race (5) x age_groups (4)
        self.groupby_field_indices = [0, 1, 2]  # gender, race, age_group in metadata
        self.factors = torch.tensor([5 * 4, 4, 1], dtype=torch.float)  # For group indexing
        self.group_names = []
        for g in range(2):  # gender
            for r in range(5):  # race
                for a in range(4):  # age group
                    gender_str = 'Male' if g == 0 else 'Female'
                    race_str = ['White', 'Black', 'Asian', 'Indian', 'Others'][r]
                    age_str = ['0-12', '13-19', '20-59', '60+'][a]
                    self.group_names.append(f'{gender_str}-{race_str}-{age_str}')

class ModifiedResNet(nn.Module):
    """ResNet50 with modified final layer for gender classification."""
    def __init__(self, num_classes):
        super().__init__()
        self.base_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', weights='IMAGENET1K_V1')
        self.base_model.fc = nn.Linear(self.base_model.fc.in_features, num_classes)
        self.to(device)

    def forward(self, x):
        return self.base_model(x)

def setup_logger(log_dir):
    """Set up logging."""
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
    """Evaluate model with group accuracies."""
    model.eval()
    y_pred, y_true, metadata = [], [], []
    with torch.no_grad():
        for x, y, meta in loader:
            x, y, meta = x.to(device, non_blocking=True), y.to(device, non_blocking=True), meta.to(device, non_blocking=True)
            logits = model(x)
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
    
    return avg_acc, worst_group_acc, group_accs, grouper.group_names, group_counts

def train_and_evaluate(dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir):
    """Train and evaluate ERM with ResNet50."""
    logger = setup_logger(log_dir)
    model = ModifiedResNet(dataset.n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_worst_group_acc = 0
    best_model_path = os.path.join(log_dir, 'best_model.pth')
    torch.save(model.state_dict(), best_model_path)
    
    for epoch in range(epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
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
        f.write(f"ERM on UTKFace: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}\n")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            f.write(f"  {name}: Acc = {acc:.4f}, Samples = {count}\n")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def main():
    set_seed(seed)
    
    if not os.path.exists(root_dir):
        raise FileNotFoundError(f"UTKFace dataset not found in {root_dir}. Download from https://www.kaggle.com/datasets/jangedoo/utkface-new")
    
    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    train_base = UTKFaceDataset(root_dir, transform=None, split='train')
    val_base = UTKFaceDataset(root_dir, transform=None, split='val')
    test_base = UTKFaceDataset(root_dir, transform=None, split='test')
    
    train_dataset = TransformedUTKFaceDataset(train_base, is_train=True)
    val_dataset = TransformedUTKFaceDataset(val_base, is_train=False)
    test_dataset = TransformedUTKFaceDataset(test_base, is_train=False)
    
    dataset_obj = type('Dataset', (), {'n_classes': train_base.n_classes})
    grouper = CombinatorialGrouper(dataset_obj, ['gender', 'race', 'age_group'])
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)
    
    # Train and evaluate
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = train_and_evaluate(
        dataset_obj, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir
    )
    
    # Print results
    print(f"ERM on UTKFace: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}")
    for name, acc, count in zip(group_names, group_accs, group_counts):
        print(f"  {name}: Acc = {acc:.4f}, Samples = {count}")

if __name__ == '__main__':
    main()