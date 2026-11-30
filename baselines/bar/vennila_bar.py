import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, random_split
import logging
from torchvision import transforms
from PIL import Image

# Hardcoded variables
root_dir = 'data/BAR'
batch_size = 256
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epochs = 100
seed = 77
log_dir = 'outputs/bar_logs/venilla_bar_77'
num_workers = 4

def set_seed(seed):
    """Set random seeds for reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True

def worker_init_fn(worker_id):
    """Initialize DataLoader worker seeds for reproducibility."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

class FlatBARImageFolder(Dataset):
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
                    self.samples.append((os.path.join(root_dir, filename), self.class_to_idx[class_name]))

        if not self.samples:
            raise FileNotFoundError(f"No valid image files found in {root_dir} with expected class prefixes.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        sample = Image.open(path).convert('RGB')
        if self.transform:
            sample = self.transform(sample)
        metadata = torch.tensor([target], dtype=torch.long)
        return sample, target, metadata

class BARRawDataset:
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
    """Wrapper to apply transformations to a dataset."""
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        if len(item) == 2:
            x, y = item
            metadata = torch.tensor([0], dtype=torch.long)
        else:
            x, y, metadata = item
        if self.transform:
            x = self.transform(x)
        return x, y, metadata
    
    @property
    def n_classes(self):
        return self.dataset.n_classes if hasattr(self.dataset, 'n_classes') else 6
    
    @property
    def metadata_array(self):
        return self.dataset.metadata_array if hasattr(self.dataset, 'metadata_array') else torch.zeros(len(self), 1, dtype=torch.long)

class CombinatorialGrouper:
    def __init__(self, dataset, groupby_fields):
        self.n_groups = dataset.n_classes
        self.groupby_field_indices = [0]
        self.factors = torch.tensor([1.0])

class ModifiedResNet(nn.Module):
    def __init__(self, base_model, num_classes):
        super(ModifiedResNet, self).__init__()
        self.base_model = base_model.to(device)
        self.fc = nn.Linear(base_model.fc.in_features, num_classes).to(device)
        self.base_model.fc = nn.Identity()
        self.to(device)

    def forward(self, x):
        x = self.base_model(x)
        logits = self.fc(x)
        return logits

class Trainer:
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
    
    def train_one_epoch(self, loader, device, epoch):
        self.model.train()
        correct, total = 0, 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            self.optimizer.step()
            predicted_labels = torch.argmax(logits, dim=1)
            correct += (predicted_labels == y).sum().item()
            total += y.size(0)
        train_acc = correct / total if total > 0 else 0.0
        return train_acc

def setup_logger(name, log_dir):
    """Set up logging to file and console, ensuring single output."""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{name.lower()}_training.log")
    try:
        file_handler = logging.FileHandler(log_file, mode='w')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(file_handler)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(stream_handler)
        logger.propagate = False
        return logger
    except IOError as e:
        print(f"Error setting up logger for {name}: {e}")
        return None

def get_train_loader(dataset, batch_size, num_workers, pin_memory, worker_init_fn):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=worker_init_fn)

def get_eval_loader(dataset, batch_size, num_workers, pin_memory, worker_init_fn):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, worker_init_fn=worker_init_fn)

def evaluate_model(model, dataset, loader, device, grouper, logger=None, split_name="test"):
    """Evaluate model on average, worst-group, and per-class accuracies, including sample counts."""
    model.eval()
    y_pred, y_true, metadata = [], [], []
    with torch.no_grad():
        for x, y, meta in loader:
            x, y, meta = x.to(device, non_blocking=True), y.to(device, non_blocking=True), meta.to(device, non_blocking=True)
            logits = model(x)
            predicted_labels = torch.argmax(logits, dim=1)
            y_pred.append(predicted_labels)
            y_true.append(y)
            metadata.append(meta)
    
    y_pred = torch.cat(y_pred)
    y_true = torch.cat(y_true)
    metadata = torch.cat(metadata)
    factors = grouper.factors.to(device, dtype=torch.float, non_blocking=True)
    
    group_indices = (metadata[:, grouper.groupby_field_indices].float() @ factors).long()
    
    y_pred = y_pred.to('cpu', non_blocking=True)
    y_true = y_true.to('cpu', non_blocking=True)
    metadata = metadata.to('cpu', non_blocking=True)
    group_indices = group_indices.to('cpu', non_blocking=True)
    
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
            group_accs.append(group_acc)
        else:
            group_accs.append(0.0)
        if logger and split_name == "test":
            logger.info(f"{split_name.capitalize()} Group {g} ({group_names[g]}): Count = {count}, Accuracy = {group_accs[-1]:.4f}")
    
    valid_group_accs = [acc for acc, count in zip(group_accs, group_counts) if count > 0]
    worst_group_acc = min(valid_group_accs) if valid_group_accs else 0.0
    
    # Log warning if average accuracy is suspiciously high
    if avg_acc > 0.99 and logger:
        logger.warning(f"{split_name.capitalize()} average accuracy is {avg_acc:.4f}, which is unusually high. Check for data leakage or evaluation errors.")
    
    return avg_acc, worst_group_acc, group_accs, group_names, group_counts

def train_and_evaluate(trainer, dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir):
    """Train and evaluate the trainer, saving the model with the highest validation average accuracy."""
    logger = setup_logger('Trainer', log_dir)
    if logger is None:
        return {}
    
    best_val_avg_acc = 0
    best_epoch = 0
    best_model_path = os.path.join(log_dir, "best_avg_model.pth")
    scheduler = CosineAnnealingLR(trainer.optimizer, T_max=epochs, eta_min=0)

    try:
        torch.save(trainer.model.state_dict(), best_model_path)
        logger.info(f"Initial model saved to {best_model_path}")
    except IOError as e:
        logger.error(f"Error saving initial model: {e}")
        return {}

    for epoch in range(epochs):
        train_acc = trainer.train_one_epoch(train_loader, device, epoch)
        scheduler.step()
        val_avg_acc, val_worst_group_acc, _, _, _ = evaluate_model(trainer.model, dataset, val_loader, device, grouper, split_name="validation")
        logger.info(f"[Epoch {epoch+1}/{epochs}] Train Acc = {train_acc:.4f}, Val Avg Acc = {val_avg_acc:.4f}, Val Worst-Group Acc = {val_worst_group_acc:.4f}")
        
        try:
            if val_avg_acc > best_val_avg_acc:
                best_val_avg_acc = val_avg_acc
                best_epoch = epoch + 1
                torch.save(trainer.model.state_dict(), best_model_path)
                logger.info(f"Model saved with new best validation average accuracy: {best_val_avg_acc:.4f} at epoch {best_epoch}")
        except IOError as e:
            logger.error(f"Error saving model: {e}")

    logger.info(f"Best validation average accuracy: {best_val_avg_acc:.4f} achieved at epoch {best_epoch}")

    results = {}
    if os.path.exists(best_model_path):
        try:
            trainer.model.load_state_dict(torch.load(best_model_path, map_location=device))
            logger.info(f"Loaded best model from {best_model_path} for final testing")
            test_avg_acc, test_worst_group_acc, group_accs, group_names, group_counts = evaluate_model(trainer.model, dataset, test_loader, device, grouper, logger, split_name="test")
            results['Best Average'] = (test_avg_acc, test_worst_group_acc, group_accs, group_names, group_counts)
        except (IOError, RuntimeError) as e:
            logger.error(f"Error loading or evaluating model from {best_model_path}: {e}")
            results['Best Average'] = (0.0, 0.0, [0.0]*6, ["Climbing", "Diving", "Fishing", "Racing", "Throwing", "Pole vaulting"], [0]*6)
    else:
        logger.error(f"Checkpoint {best_model_path} not found.")
        results['Best Average'] = (0.0, 0.0, [0.0]*6, ["Climbing", "Diving", "Fishing", "Racing", "Throwing", "Pole vaulting"], [0]*6)
    
    return results

def main():
    """Main function to train on BAR train dataset, validate on validation dataset, and evaluate on test dataset."""
    set_seed(seed)

    # Verify dataset directory
    if not os.path.exists(os.path.join(root_dir, 'train')) or not os.path.exists(os.path.join(root_dir, 'test')):
        print(f"Error: BAR dataset not found in {root_dir}. Ensure 'train' and 'test' folders exist.")
        return
    
    # Define transformations (no augmentations)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    try:
        raw_dataset = BARRawDataset(root_dir)
        train_dataset = TransformedDataset(raw_dataset.get_subset("train"), transform=transform)
        test_full_dataset = TransformedDataset(raw_dataset.get_subset("test"), transform=transform)
        
        # Split test dataset into 50% validation and 50% test
        test_size = len(test_full_dataset)
        val_size = test_size // 2
        test_size = test_size - val_size
        val_dataset, test_dataset = random_split(test_full_dataset, [val_size, test_size], generator=torch.Generator().manual_seed(seed))
        
        # Update metadata_array for split datasets
        val_dataset.metadata_array = test_full_dataset.metadata_array[val_dataset.indices]
        test_dataset.metadata_array = test_full_dataset.metadata_array[test_dataset.indices]
        val_dataset.n_classes = test_full_dataset.n_classes
        test_dataset.n_classes = test_full_dataset.n_classes
    except Exception as e:
        print(f"Error loading BAR dataset: {e}")
        return
    
    grouper = CombinatorialGrouper(raw_dataset, ['class_group'])
    
    # Setup logger
    logger = setup_logger('Trainer', log_dir)
    if logger:
        logger.info(f"Device: {device}")
        logger.info(f"Train dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")
        logger.info(f"Test dataset size: {len(test_dataset)}")
        # Verify no overlap between train and test datasets
        train_paths = set(os.path.join(root_dir, 'train', s[0]) for s in raw_dataset.get_subset("train").samples)
        test_paths = set(os.path.join(root_dir, 'test', s[0]) for s in raw_dataset.get_subset("test").samples)
        if train_paths & test_paths:
            logger.warning("Overlap detected between train and test datasets. Check dataset integrity.")
    
    # Create data loaders
    train_loader = get_train_loader(train_dataset, batch_size, num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    val_loader = get_eval_loader(val_dataset, batch_size, num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    test_loader = get_eval_loader(test_dataset, batch_size, num_workers, pin_memory=True, worker_init_fn=worker_init_fn)
    
    # Initialize model and optimizer
    try:
        base_model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', weights='IMAGENET1K_V1').to(device)
        model = ModifiedResNet(base_model, raw_dataset.n_classes).to(device)
    except Exception as e:
        print(f"Error initializing model: {e}")
        return
    
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    trainer = Trainer(model, optimizer)
    
    # Train and evaluate
    results = train_and_evaluate(trainer, raw_dataset, train_loader, val_loader, test_loader, grouper, epochs, device, log_dir)
    
    # Write results to test log
    test_log_path = os.path.join(log_dir, 'test.txt')
    with open(test_log_path, 'w') as test_log_file:
        for name, (avg_acc, worst_group_acc, group_accs, group_names, group_counts) in results.items():
            test_log_file.write(f"Trainer {name}:\n")
            test_log_file.write(f"Test Class Accuracies:\n")
            for g_name, g_acc, g_count in zip(group_names, group_accs, group_counts):
                print(f"  {g_name}: Acc = {g_acc:.4f}, Samples = {g_count}")
                test_log_file.write(f"  {g_name}: Acc = {g_acc:.4f}, Samples = {g_count}\n")
            print(f"Trainer {name}: Test Avg Acc = {avg_acc:.4f}, Test Worst-Group Acc = {worst_group_acc:.4f}")
            test_log_file.write(f"Trainer {name}: Test Avg Acc = {avg_acc:.4f}, Test Worst-Group Acc = {worst_group_acc:.4f}\n")
            test_log_file.write("\n")

if __name__ == "__main__":
    main()