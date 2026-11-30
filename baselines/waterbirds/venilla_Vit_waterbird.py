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
from transformers import ViTImageProcessor, ViTForImageClassification
from torch.utils.data import Dataset
import logging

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

class TransformedDataset(Dataset):
    """Apply transformations to a WILDS dataset."""
    def __init__(self, dataset, processor=None):
        self.dataset = dataset
        self.processor = processor
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        x, y, metadata = self.dataset[idx]
        if self.processor:
            x = self.processor(x, return_tensors="pt")['pixel_values'].squeeze(0)  # Remove batch dim
        return x, y, metadata
    
    @property
    def n_classes(self):
        return self.dataset.n_classes
    
    @property
    def collate(self):
        return self.dataset.collate
    
    @property
    def metadata_array(self):
        return self.dataset.metadata_array

class ModifiedViT(nn.Module):
    """Vision Transformer with modified classification head."""
    def __init__(self, num_classes):
        super().__init__()
        self.base_model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=num_classes,
            ignore_mismatched_sizes=True  # Allows replacing the classifier head
        )
        self.to('cuda')

    def forward(self, x):
        outputs = self.base_model(pixel_values=x)
        return outputs.logits

def setup_logger(log_dir):
    """Set up logging."""
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger('ERM')
    logger.setLevel(logging.INFO)
    handler = logging.FileHandler(os.path.join(log_dir, 'erm_training.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler())
    return logger

def evaluate_model(model, dataset, loader, device, grouper):
    """Evaluate model on test set."""
    model.eval()
    y_pred, y_true, metadata = [], [], []
    with torch.no_grad():
        for x, y, meta in loader:
            x, y, meta = x.to(device), y.to(device), meta.to(device)
            logits = model(x)
            y_pred.append(torch.argmax(logits, dim=1))
            y_true.append(y)
            metadata.append(meta)
    
    y_pred = torch.cat(y_pred).cpu()
    y_true = torch.cat(y_true).cpu()
    metadata = torch.cat(metadata).cpu()
    factors = torch.tensor(grouper.factors, dtype=torch.float, device='cpu')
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
    """Train and evaluate ERM with Vision Transformer."""
    logger = setup_logger(log_dir)
    
    model = ModifiedViT(dataset.n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_worst_group_acc = 0
    best_model_path = os.path.join(log_dir, 'best_model.pth')
    torch.save(model.state_dict(), best_model_path)
    
    for epoch in range(epochs):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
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
        f.write(f"ERM: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}\n")
        for name, acc, count in zip(group_names, group_accs, group_counts):
            f.write(f"  {name}: Acc = {acc:.4f}, Samples = {count}\n")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def main():
    set_seed(42)  # Fixed seed for reproducibility
    
    # Load ViT image processor
    processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224')
    
    # Load dataset
    root_dir = 'data'
    log_dir = 'outputs/water_bird_logs/waterbirds_erm2_vit_42'
    dataset = get_dataset(dataset="waterbirds", root_dir=root_dir, download=True)
    train_dataset = TransformedDataset(dataset.get_subset("train"), processor=processor)
    val_dataset = TransformedDataset(dataset.get_subset("val"), processor=processor)
    test_dataset = TransformedDataset(dataset.get_subset("test"), processor=processor)
    grouper = CombinatorialGrouper(dataset, ['y', 'background'])
    
    # Data loaders
    train_loader = get_train_loader('standard', train_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    val_loader = get_eval_loader('standard', val_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    test_loader = get_eval_loader('standard', test_dataset, batch_size=128, pin_memory=True, num_workers=4, worker_init_fn=worker_init_fn)
    
    # Train and evaluate
    avg_acc, worst_group_acc, group_accs, group_names, group_counts = train_and_evaluate(
        dataset, train_loader, val_loader, test_loader, grouper, epochs=100, device='cuda', log_dir=log_dir
    )
    
    # Print results
    print(f"ERM: Avg Acc = {avg_acc:.4f}, Worst-Group Acc = {worst_group_acc:.4f}")
    for name, acc, count in zip(group_names, group_accs, group_counts):
        print(f"  {name}: Acc = {acc:.4f}, Samples = {count}")

if __name__ == '__main__':
    main()