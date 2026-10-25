"""Unit tests for data loading, preprocessing, normalization, and validation."""

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from src.data.datasets import CharTokenizer, ShakespeareSequenceDataset, format_dataset_summary, load_dataset
from src.data.preprocessing import (
    TabularStandardizer,
    deterministic_split_indices,
    normalize_image_tensor,
    seed_worker,
    validate_dataset_splits,
)


def test_normalize_image_tensor_stats():
    x = torch.ones(1, 28, 28) * 0.1307
    out = normalize_image_tensor(x, mean=0.1307, std=0.3081)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def test_normalize_image_tensor_invalid_std():
    with pytest.raises(ValueError):
        normalize_image_tensor(torch.ones(1, 4, 4), std=0.0)


def test_tabular_standardizer_no_leakage():
    rng = np.random.default_rng(0)
    x_tr = rng.normal(loc=10.0, scale=2.0, size=(200, 5)).astype(np.float32)
    x_te = rng.normal(loc=50.0, scale=10.0, size=(50, 5)).astype(np.float32)

    std = TabularStandardizer()
    tr_norm = std.fit_transform(x_tr)
    te_norm = std.transform(x_te)

    assert np.allclose(tr_norm.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(tr_norm.std(axis=0), 1.0, atol=1e-4)
    # Test set normalized with train stats will NOT have mean 0
    assert abs(te_norm.mean()) > 5.0


def test_tabular_standardizer_unfitted_raises():
    with pytest.raises(RuntimeError):
        TabularStandardizer().transform(np.ones((2, 3)))


def test_deterministic_split_indices_no_overlap():
    tr1, va1 = deterministic_split_indices(100, 0.2, seed=42)
    tr2, va2 = deterministic_split_indices(100, 0.2, seed=42)
    assert tr1 == tr2
    assert va1 == va2
    assert len(set(tr1).intersection(set(va1))) == 0
    assert len(tr1) == 80 and len(va1) == 20


def test_deterministic_split_indices_invalid():
    with pytest.raises(ValueError):
        deterministic_split_indices(100, 1.5, seed=42)


def test_validate_dataset_splits_catches_nan_and_bad_label():
    good = TensorDataset(torch.randn(10, 4), torch.randint(0, 3, (10,)))
    res_ok = validate_dataset_splits(good, good, good, num_classes=3, expected_x_shape=(4,))
    assert res_ok["passed"]

    bad_nan = TensorDataset(torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]), torch.tensor([0]))
    res_nan = validate_dataset_splits(bad_nan, good, good, num_classes=3, expected_x_shape=(4,))
    assert not res_nan["passed"]

    bad_lbl = TensorDataset(torch.randn(2, 4), torch.tensor([0, 99]))
    res_lbl = validate_dataset_splits(bad_lbl, good, good, num_classes=3, expected_x_shape=(4,))
    assert not res_lbl["passed"]


def test_char_tokenizer_roundtrip_and_sequence_dataset():
    text = "Hello, world! This is a deterministic test corpus." * 5
    tok = CharTokenizer(text)
    ids = tok.encode("Hello")
    assert tok.decode(ids) == "Hello"
    ds = ShakespeareSequenceDataset(torch.tensor(tok.encode(text)), seq_len=16, stride=4)
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    assert torch.equal(x[1:], y[:-1])


@pytest.mark.parametrize("ds_name", ["mnist", "covertype", "tiny_shakespeare"])
def test_load_all_three_datasets_synthetic_and_deterministic(ds_name, tmp_path):
    b1 = load_dataset(
        ds_name,
        batch_size=16,
        seed=42,
        data_dir=tmp_path,
        allow_download=False,
        synthetic=True,
        seq_len=16,
        max_train_samples=64,
        max_val_samples=16,
        max_test_samples=16,
    )
    b2 = load_dataset(
        ds_name,
        batch_size=16,
        seed=42,
        data_dir=tmp_path,
        allow_download=False,
        synthetic=True,
        seq_len=16,
        max_train_samples=64,
        max_val_samples=16,
        max_test_samples=16,
    )
    assert b1.validation["passed"]
    summary = format_dataset_summary(b1)
    assert "Data validation: PASSED" in summary

    x1, y1 = next(iter(b1.train_loader))
    x2, y2 = next(iter(b2.train_loader))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_load_unknown_dataset_raises():
    with pytest.raises(ValueError):
        load_dataset("nonexistent_dataset")


def test_seed_worker_executes():
    torch.manual_seed(123)
    seed_worker(0)
