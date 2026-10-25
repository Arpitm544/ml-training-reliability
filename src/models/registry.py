"""Model registry for instantiating architectures from configuration."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch.nn as nn

from src.models.cnn import CNN
from src.models.mlp import MLP
from src.models.transformer import TransformerLM

MODEL_REGISTRY: Dict[str, Callable[..., nn.Module]] = {
    "mlp": MLP,
    "cnn": CNN,
    "transformer": TransformerLM,
}


def register_model(name: str, builder: Callable[..., nn.Module]) -> None:
    """Register a model constructor under a normalized lowercase name."""
    MODEL_REGISTRY[name.lower().strip()] = builder


def list_models() -> List[str]:
    """Return registered model names."""
    return sorted(MODEL_REGISTRY.keys())


def build_model(model_cfg: Dict[str, Any], activation_checkpointing: bool = False) -> nn.Module:
    """Instantiate a registered model from a config dictionary."""
    cfg = dict(model_cfg)
    name = str(cfg.pop("name", "")).lower().strip()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list_models()}")

    builder = MODEL_REGISTRY[name]
    cfg.setdefault("activation_checkpointing", activation_checkpointing)

    if name == "mlp":
        return builder(
            input_dim=cfg.get("input_dim", 54),
            hidden_dims=cfg.get("hidden_dims", [128, 64]),
            num_classes=cfg.get("num_classes", 7),
            dropout=cfg.get("dropout", 0.1),
            use_norm=cfg.get("use_norm", True),
            activation_checkpointing=cfg["activation_checkpointing"],
        )
    if name == "cnn":
        return builder(
            in_channels=cfg.get("in_channels", 1),
            num_classes=cfg.get("num_classes", 10),
            base_channels=cfg.get("base_channels", 16),
            dropout=cfg.get("dropout", 0.1),
            activation_checkpointing=cfg["activation_checkpointing"],
        )
    if name == "transformer":
        return builder(
            vocab_size=cfg.get("vocab_size", 128),
            embed_dim=cfg.get("embed_dim", 64),
            num_heads=cfg.get("num_heads", 4),
            num_layers=cfg.get("num_layers", 2),
            ffn_dim=cfg.get("ffn_dim", 128),
            max_len=cfg.get("max_len", 512),
            dropout=cfg.get("dropout", 0.1),
            activation_checkpointing=cfg["activation_checkpointing"],
        )
    return builder(**cfg)
