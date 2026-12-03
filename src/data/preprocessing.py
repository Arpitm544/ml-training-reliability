"""Deterministic splitting and train-only normalization."""
import random

import numpy as np
import torch


def normalize_image_tensor(tensor, mean=0.1307, std=0.3081):
    if std <= 0:
        raise ValueError("Image standard deviation must be positive")
    return (tensor - mean) / std


class TabularStandardizer:
    def __init__(self):
        self.mean = None
        self.scale = None

    def fit_transform(self, features):
        self.mean = features.mean(axis=0)
        std = features.std(axis=0)
        self.scale = np.where(std == 0, 1, std)
        return self.transform(features)

    def transform(self, features):
        if self.mean is None:
            raise RuntimeError("Fit the standardizer on the training set first")
        return (features - self.mean) / self.scale


def deterministic_split_indices(size, val_split, seed):
    val_size = int(size * val_split)
    if not 0 < val_split < 1 or not 0 < val_size < size:
        raise ValueError("Validation split must leave samples in both splits")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[val_size:], order[:val_size]


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def validate_dataset_splits(train, val, test, num_classes, expected_x_shape):
    errors = []
    for name, dataset in (("train", train), ("validation", val), ("test", test)):
        if not len(dataset):
            errors.append(f"{name}: empty split")
            continue
        # Training and evaluation also check for non-finite values at runtime.
        for index in np.linspace(0, len(dataset) - 1, min(len(dataset), 256), dtype=int):
            x, y = dataset[int(index)]
            y = torch.as_tensor(y)
            if (tuple(x.shape) != expected_x_shape or not torch.isfinite(x).all()
                    or y.is_floating_point() or not ((y >= 0) & (y < num_classes)).all()):
                errors.append(f"{name}: invalid feature or label at index {index}")
                break
    return {"passed": not errors, "errors": errors}
