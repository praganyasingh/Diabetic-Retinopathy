"""
Dataset loading.

Expects data/processed/{train,val,test}/{0,1}/*.png — produced by
scripts/prepare_presplit_dataset.py (train, val) and
scripts/prepare_messidor_test.py (test), which already applied the
preprocessing in src/preprocessing.py. DR datasets are usually skewed toward
"not referable", so training gets a WeightedRandomSampler that balances the
two classes — without this, the model can learn to mostly predict the
majority class and still get decent-looking accuracy while being useless.
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.config import DATA_PROCESSED_DIR, IMG_SIZE, BATCH_SIZE, IMAGENET_MEAN, IMAGENET_STD

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def _make_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    targets = [label for _, label in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))
    class_weights = 1.0 / class_counts.float()
    sample_weights = [class_weights[t] for t in targets]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def get_dataloaders(batch_size: int = BATCH_SIZE):
    train_dir = os.path.join(DATA_PROCESSED_DIR, "train")
    val_dir = os.path.join(DATA_PROCESSED_DIR, "val")
    test_dir = os.path.join(DATA_PROCESSED_DIR, "test")

    for d in (train_dir, val_dir, test_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(
                f"Expected {d} to exist. Run scripts/prepare_presplit_dataset.py (train/val) and scripts/prepare_messidor_test.py (test) first."
            )

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=eval_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transforms)

    sampler = _make_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    return train_loader, val_loader, test_loader
