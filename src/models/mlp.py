"""Multi-Layer Perceptron (MLP) architecture using custom linear and norm layers."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.models.custom_components import CustomLayerNorm, CustomLinear


class MLP(nn.Module):
    """Configurable MLP for tabular or flattened classification tasks."""

    def __init__(
        self,
        input_dim: int = 54,
        hidden_dims: Sequence[int] = (128, 64),
        num_classes: int = 7,
        dropout: float = 0.1,
        use_norm: bool = True,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.activation_checkpointing = activation_checkpointing

        blocks: List[nn.Module] = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers: List[nn.Module] = [CustomLinear(in_dim, h_dim)]
            if use_norm:
                layers.append(CustomLayerNorm(h_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            blocks.append(nn.Sequential(*layers))
            in_dim = h_dim

        self.blocks = nn.ModuleList(blocks)
        self.classifier = CustomLinear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.view(x.size(0), -1)
        for block in self.blocks:
            if self.activation_checkpointing and self.training and x.requires_grad:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.classifier(x)
