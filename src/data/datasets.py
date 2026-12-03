"""Load MNIST, UCI Covertype, or Tiny Shakespeare for a seeded experiment."""
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from .preprocessing import (
    TabularStandardizer,
    deterministic_split_indices,
    normalize_image_tensor,
    seed_worker,
    validate_dataset_splits,
)


class CharTokenizer:
    def __init__(self, text):
        self.characters = sorted(set(text))
        self.indices = {char: index for index, char in enumerate(self.characters)}
        self.vocab_size = len(self.characters)

    def encode(self, text):
        return [self.indices[char] for char in text]

    def decode(self, tokens):
        return "".join(self.characters[token] for token in tokens)


class ShakespeareSequenceDataset(Dataset):
    def __init__(self, tokens, seq_len, stride):
        if seq_len < 1 or stride < 1:
            raise ValueError("Sequence length and stride must be positive")
        self.tokens = tokens
        self.seq_len = seq_len
        self.stride = stride

    def __len__(self):
        return max(0, (len(self.tokens) - self.seq_len - 1) // self.stride + 1)

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        window = self.tokens[start:start + self.seq_len + 1]
        return window[:-1], window[1:]


@dataclass
class DatasetBundle:
    name: str
    task_type: str
    num_classes: int
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    validation: dict
    tokenizer: CharTokenizer | None = None
    is_synthetic: bool = False

    @property
    def batch_size(self):
        return self.train_loader.batch_size

    @property
    def train_samples(self):
        return len(self.train_loader.dataset)

    @property
    def val_samples(self):
        return len(self.val_loader.dataset)

    @property
    def test_samples(self):
        return len(self.test_loader.dataset)


def _mnist_transform(image):
    from torchvision.transforms.functional import to_tensor

    return normalize_image_tensor(to_tensor(image))


def _mnist(data_dir, allow_download, synthetic, val_split, seed):
    if synthetic:
        rng = torch.Generator().manual_seed(seed)
        data, test = [
            TensorDataset(torch.randn(size, 1, 28, 28, generator=rng),
                          torch.randint(10, (size,), generator=rng))
            for size in (400, 100)
        ]
    else:
        from torchvision.datasets import MNIST

        data = MNIST(data_dir, train=True, download=allow_download, transform=_mnist_transform)
        test = MNIST(data_dir, train=False, download=allow_download, transform=_mnist_transform)
    train_indices, val_indices = deterministic_split_indices(len(data), val_split, seed)
    return Subset(data, train_indices), Subset(data, val_indices), test


def _covertype(data_dir, allow_download, synthetic, val_split, seed):
    from sklearn.datasets import fetch_covtype
    from sklearn.model_selection import train_test_split

    if synthetic:
        rng = np.random.default_rng(seed)
        features = rng.standard_normal((500, 54), dtype=np.float32)
        labels = rng.integers(0, 7, size=len(features))
    else:
        features, labels = fetch_covtype(
            data_home=data_dir, download_if_missing=allow_download, return_X_y=True
        )
        features = features.astype(np.float32)
        labels = labels.astype(np.int64) - 1

    train_val, test = train_test_split(
        np.arange(len(labels)), test_size=0.15, random_state=seed, stratify=labels
    )
    train_rel, val_rel = deterministic_split_indices(len(train_val), val_split, seed)
    train, val = train_val[train_rel], train_val[val_rel]
    standardizer = TabularStandardizer()
    train_features = standardizer.fit_transform(features[train])
    return tuple(
        TensorDataset(torch.from_numpy(values), torch.from_numpy(labels[indices]))
        for indices, values in (
            (train, train_features),
            (val, standardizer.transform(features[val])),
            (test, standardizer.transform(features[test])),
        )
    )


def _shakespeare(data_dir, allow_download, synthetic, val_split, seq_len):
    if synthetic:
        text = "To be, or not to be: that is the question.\n" * max(250, seq_len)
    else:
        path = Path(data_dir) / "tiny_shakespeare.txt"
        if not path.exists():
            if not allow_download:
                raise FileNotFoundError(path)
            url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            with urlopen(url, timeout=60) as response:
                text = response.read().decode("utf-8")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        text = path.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    before_test = int(len(tokens) * 0.9)
    before_val = before_test - int(before_test * val_split)
    stride = max(1, seq_len // 2)
    splits = tuple(
        ShakespeareSequenceDataset(part, seq_len, stride)
        for part in (tokens[:before_val], tokens[before_val:before_test], tokens[before_test:])
    )
    return splits, tokenizer


def load_dataset(name, batch_size=64, val_split=0.1, seed=42, data_dir="data",
                 num_workers=0, allow_download=True, synthetic=False, seq_len=64,
                 max_train_samples=None, max_val_samples=None, max_test_samples=None):
    """Build loaders whose order depends only on the dataset and seed."""
    if not 0 < val_split < 1:
        raise ValueError("Validation split must be between zero and one")
    tokenizer = None
    task = "classification"
    if name == "mnist":
        splits = _mnist(data_dir, allow_download, synthetic, val_split, seed)
        display, classes, shape = "MNIST", 10, (1, 28, 28)
    elif name == "covertype":
        splits = _covertype(data_dir, allow_download, synthetic, val_split, seed)
        display, classes, shape = "UCI Covertype", 7, (54,)
    elif name == "tiny_shakespeare":
        splits, tokenizer = _shakespeare(data_dir, allow_download, synthetic, val_split, seq_len)
        display, classes, shape = "Tiny Shakespeare", tokenizer.vocab_size, (seq_len,)
        task = "language_modeling"
    else:
        raise ValueError(f"Unknown dataset: {name}")

    loaders = []
    limits = (max_train_samples, max_val_samples, max_test_samples)
    for index, (split, limit) in enumerate(zip(splits, limits)):
        if limit is not None:
            if limit < 1:
                raise ValueError("Sample limits must be positive")
            splits_limit = min(len(split), limit)
            split = Subset(split, range(splits_limit))
        loaders.append(DataLoader(
            split, batch_size=batch_size, shuffle=index == 0,
            generator=torch.Generator().manual_seed(seed + index),
            num_workers=num_workers, worker_init_fn=seed_worker,
        ))

    validation = validate_dataset_splits(
        *(loader.dataset for loader in loaders), num_classes=classes, expected_x_shape=shape
    )
    if not validation["passed"]:
        raise ValueError("; ".join(validation["errors"]))
    return DatasetBundle(display, task, classes, *loaders, validation, tokenizer, synthetic)


def format_dataset_summary(bundle):
    status = "PASSED" if bundle.validation["passed"] else "FAILED"
    return (
        f"{bundle.name}: {bundle.train_samples:,} train, {bundle.val_samples:,} validation, "
        f"{bundle.test_samples:,} test\nData validation: {status}"
    )
