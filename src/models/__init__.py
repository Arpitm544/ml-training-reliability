"""Custom neural network components, architectures, and model registry."""

from src.models.cnn import CNN
from src.models.custom_components import (
    CustomLayerNorm,
    CustomLinear,
    CustomMultiheadAttention,
    LinearFunction,
    PositionalEncoding,
    stable_log_softmax,
    stable_softmax,
)
from src.models.mlp import MLP
from src.models.registry import MODEL_REGISTRY, build_model, list_models, register_model
from src.models.transformer import TransformerLM

__all__ = [
    "CNN",
    "MLP",
    "TransformerLM",
    "CustomLayerNorm",
    "CustomLinear",
    "CustomMultiheadAttention",
    "LinearFunction",
    "PositionalEncoding",
    "stable_log_softmax",
    "stable_softmax",
    "MODEL_REGISTRY",
    "build_model",
    "list_models",
    "register_model",
]
