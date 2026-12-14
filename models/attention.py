"""Hand-written scaled dot-product self-attention classifier.

No torch.nn.MultiheadAttention / F.scaled_dot_product_attention: the attention is computed
explicitly so the weight matrix can be returned to the user.

    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + M ) V

where M is 0 for real keys and -inf for padding keys. A <cls> token is prepended; its output
vector (row 0) feeds the classifier, so row 0 of the attention matrix is exactly how much each
word's value vector contributed to the decision.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                                 key_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k, v: (B, L, d_k). key_mask: (B, L) bool, True = real token.
    Returns (output (B, L, d_v), weights (B, L, L)); each weights row sums to 1 over real keys."""
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)            # (B, L, L)
    if key_mask is not None:
        scores = scores.masked_fill(~key_mask[:, None, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class SinusoidalPositionalEncoding(nn.Module):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(pos / 10000^(2i/d))."""

    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class SelfAttentionBlock(nn.Module):
    """One single-head self-attention block (pre-norm) with a position-wise feed-forward layer."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm1(x)
        attn_out, weights = scaled_dot_product_attention(self.w_q(h), self.w_k(h), self.w_v(h), mask)
        x = x + self.drop(self.w_o(attn_out))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, weights


class AttentionClassifier(nn.Module):
    model_type = "attention"
    uses_cls = True

    def __init__(self, vocab_size: int, d_model: int = 128, d_ff: int = 256, n_classes: int = 2,
                 dropout: float = 0.2, max_len: int = 1024, pad_id: int = 0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.block = SelfAttentionBlock(d_model, d_ff, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor | None = None):
        """ids, mask: (B, L) with ids[:, 0] == <cls>. Returns (logits (B, C), attention (B, L, L))."""
        x = self.drop(self.pos(self.embed(ids) * self.scale))
        x, weights = self.block(x, mask)
        return self.head(self.norm(x[:, 0])), weights
