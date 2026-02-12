"""
dataset.py
──────────
PyTorch Dataset + DataLoader factory for the
140k Real and Fake Faces dataset.

Labels:  0 = REAL  |  1 = FAKE
"""

import os
import random
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

import config


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

def get_train_transform(img_size: int = config.IMG_SIZE) -> T.Compose:
    """
    Aggressive augmentation to prevent overfitting on texture-heavy fakes.
    Augments ONLY the training split.
    """
    return T.Compose([
        T.Resize((img_size + 20, img_size + 20)),
        T.RandomCrop(img_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=15),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.05),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        T.ToTensor(),
        T.Normalize(mean=config.MEAN, std=config.STD),
    ])


def get_val_transform(img_size: int = config.IMG_SIZE) -> T.Compose:
    """Deterministic transform for validation / test — no augmentation."""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=config.MEAN, std=config.STD),
    ])


def get_gradcam_transform(img_size: int = config.IMG_SIZE) -> T.Compose:
    """Same as val transform — used by Grad-CAM to get model-ready tensors."""
    return get_val_transform(img_size)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset class
# ─────────────────────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    Binary face dataset.

    Attributes
    ----------
    paths : list of Path
    labels : list of int  (0=real, 1=fake)
    transform : torchvision transform
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(
        self,
        paths: List[Path],
        labels: List[int],
        transform: Optional[T.Compose] = None,
    ):
        assert len(paths) == len(labels), "paths and labels must be same length"
        self.paths   = paths
        self.labels  = labels
        self.transform = transform or get_val_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path  = self.paths[idx]
        label = self.labels[idx]

        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            # Return black image on corrupt file — rare in this dataset
            print(f"[WARNING] Could not open {path}: {e}")
            img = Image.new("RGB", (config.IMG_SIZE, config.IMG_SIZE))

        if self.transform:
            img = self.transform(img)

        return img, label

    @property
    def class_weights(self) -> torch.Tensor:
        """Return per-class weights for WeightedRandomSampler (handles imbalance)."""
        n_real = self.labels.count(0)
        n_fake = self.labels.count(1)
        total  = len(self.labels)
        w_real = total / (2 * n_real) if n_real else 1.0
        w_fake = total / (2 * n_fake) if n_fake else 1.0
        weights = [w_real if l == 0 else w_fake for l in self.labels]
        return torch.tensor(weights, dtype=torch.float)


# ─────────────────────────────────────────────────────────────────────────────
# Data-gathering helpers
# ─────────────────────────────────────────────────────────────────────────────

def _collect_images(directory: Path) -> List[Path]:
    """Return sorted list of image paths under a directory."""
    if not directory.exists():
        return []
    paths = [
        p for p in sorted(directory.rglob("*"))
        if p.suffix.lower() in FaceDataset.EXTENSIONS
    ]
    return paths


def _build_path_label_lists(
    real_dir: Path,
    fake_dir: Path,
    subset_size: Optional[int] = None,
) -> Tuple[List[Path], List[int]]:
    """
    Collect images from real_dir (label=0) and fake_dir (label=1).
    If subset_size is set, sub-sample equally from each class.
    """
    real_paths = _collect_images(real_dir)
    fake_paths = _collect_images(fake_dir)

    if not real_paths:
        raise FileNotFoundError(
            f"No images found in {real_dir}. "
            "Run `python setup_dataset.py` first."
        )
    if not fake_paths:
        raise FileNotFoundError(
            f"No images found in {fake_dir}. "
            "Run `python setup_dataset.py` first."
        )

    if subset_size is not None:
        per_class = subset_size // 2
        real_paths = random.sample(real_paths, min(per_class, len(real_paths)))
        fake_paths = random.sample(fake_paths, min(per_class, len(fake_paths)))

    paths  = real_paths + fake_paths
    labels = [0] * len(real_paths) + [1] * len(fake_paths)
    return paths, labels


# ─────────────────────────────────────────────────────────────────────────────
# Public factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    subset_size: Optional[int] = None,
    batch_size:  int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
    pin_memory:  bool = config.PIN_MEMORY,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders.

    The Kaggle dataset has a pre-built test split under test/ real/ & fake/.
    Train and val are created by splitting the train/ folder.

    Returns
    -------
    train_loader, val_loader, test_loader
    """
    # ── Training pool (train/real + train/fake) ──────────────────────────────
    train_paths, train_labels = _build_path_label_lists(
        config.REAL_DIR, config.FAKE_DIR, subset_size=subset_size
    )

    # ── Stratified train / val split ─────────────────────────────────────────
    val_frac_adjusted = config.VAL_FRAC / (1 - config.TEST_FRAC)
    tr_paths, vl_paths, tr_labels, vl_labels = train_test_split(
        train_paths, train_labels,
        test_size=val_frac_adjusted,
        stratify=train_labels,
        random_state=config.RANDOM_SEED,
    )

    # ── Test set (pre-split by Kaggle) ────────────────────────────────────────
    if config.TEST_REAL.exists() and config.TEST_FAKE.exists():
        te_paths, te_labels = _build_path_label_lists(
            config.TEST_REAL, config.TEST_FAKE,
            subset_size=(subset_size // 5) if subset_size else None,
        )
    else:
        # Fallback: carve 10 % off training pool
        tr_paths, te_paths, tr_labels, te_labels = train_test_split(
            tr_paths, tr_labels,
            test_size=config.TEST_FRAC / (1 - config.VAL_FRAC),
            stratify=tr_labels,
            random_state=config.RANDOM_SEED,
        )

    print(
        f"  Dataset split → "
        f"Train: {len(tr_paths):,}  |  "
        f"Val: {len(vl_paths):,}  |  "
        f"Test: {len(te_paths):,}"
    )

    # ── Build Datasets ────────────────────────────────────────────────────────
    train_ds = FaceDataset(tr_paths, tr_labels, transform=get_train_transform())
    val_ds   = FaceDataset(vl_paths, vl_labels, transform=get_val_transform())
    test_ds  = FaceDataset(te_paths, te_labels, transform=get_val_transform())

    # ── Weighted sampler for training (handles any class imbalance) ───────────
    sample_weights  = train_ds.class_weights
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


def get_test_dataset(subset_size: Optional[int] = None) -> FaceDataset:
    """Return raw test FaceDataset (no DataLoader) for Grad-CAM sampling."""
    if config.TEST_REAL.exists() and config.TEST_FAKE.exists():
        te_paths, te_labels = _build_path_label_lists(
            config.TEST_REAL, config.TEST_FAKE, subset_size=subset_size
        )
    else:
        paths, labels = _build_path_label_lists(
            config.REAL_DIR, config.FAKE_DIR, subset_size=subset_size
        )
        _, te_paths, _, te_labels = train_test_split(
            paths, labels,
            test_size=config.TEST_FRAC,
            stratify=labels,
            random_state=config.RANDOM_SEED,
        )
    return FaceDataset(te_paths, te_labels, transform=get_val_transform())
