"""Transformer language model architecture for next-token prediction."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.models.custom_components import (
    CustomLayerNorm,
    CustomLinear,
    CustomMultiheadAttention,
    PositionalEncoding,
)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with custom self-attention and feed-forward network."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = CustomLayerNorm(embed_dim)
        self.attention = CustomMultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = CustomLayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            CustomLinear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            CustomLinear(ffn_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), attn_mask=causal_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerLM(nn.Module):
    """Autoregressive Transformer for Tiny Shakespeare next-token prediction."""

    def __init__(
        self,
        vocab_size: int = 128,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 128,
        max_len: int = 512,
        dropout: float = 0.1,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.activation_checkpointing = activation_checkpointing
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_enc = PositionalEncoding(embed_dim, max_len=max_len, dropout=dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, ffn_dim, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = CustomLayerNorm(embed_dim)
        self.lm_head = CustomLinear(embed_dim, vocab_size)

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        x = self.pos_enc(self.token_emb(input_ids))
        causal_mask = self._build_causal_mask(seq_len, input_ids.device)
        for block in self.blocks:
            if self.activation_checkpointing and self.training and x.requires_grad:
                x = checkpoint(block, x, causal_mask, use_reentrant=False)
            else:
                x = block(x, causal_mask=causal_mask)
        x = self.final_norm(x)
        return self.lm_head(x)
