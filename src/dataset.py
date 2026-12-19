import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset, random_split

class TransformSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.dataset = subset.dataset
        self.indices = subset.indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        path, target = self.dataset.samples[self.indices[idx]]
        sample = self.dataset.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, target

def get_data_loaders(data_dir, batch_size=32):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: '{data_dir}'. "
            "Download the Animals-10 dataset (Kaggle) and extract class folders into './data/raw-img', "
            "or pass --data_path <path>."
        )

    print(f"Loading data from {data_dir}...")
    
    # Standard ImageNet normalization
    stats = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(*stats)
    ])
    
    # Load without a shared transform so train/val keep separate transforms
    full_ds = datasets.ImageFolder(root=data_dir)
    classes = full_ds.classes
    
    train_len = int(0.8 * len(full_ds))
    val_len = len(full_ds) - train_len
    train_split, val_split = random_split(full_ds, [train_len, val_len])
    
    train_ds = TransformSubset(train_split, transform=train_tf)
    val_ds = TransformSubset(val_split, transform=val_tf)

    use_cuda = torch.cuda.is_available()
    num_workers = 4 if use_cuda else 0

    loaders = {
        'train': DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_cuda),
        'val': DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_cuda)
    }
    return loaders, classes