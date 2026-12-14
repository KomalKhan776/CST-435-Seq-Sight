"""Recurrent baseline: embedding -> bidirectional LSTM over a PackedSequence -> linear head.

Packing means the LSTM stops at each review's true length, so padding never leaks into the
final hidden state (no mask needed inside the recurrence).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMClassifier(nn.Module):
    model_type = "lstm"
    uses_cls = False

    def __init__(self, vocab_size: int, d_model: int = 128, hidden: int = 96, n_classes: int = 2,
                 dropout: float = 0.2, pad_id: int = 0, bidirectional: bool = True):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(d_model, hidden, batch_first=True, bidirectional=bidirectional)
        self.head = nn.Linear(hidden * (2 if bidirectional else 1), n_classes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor):
        """Returns (logits (B, C), None) - the recurrent model has no attention matrix."""
        x = self.drop(self.embed(ids))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        h = torch.cat([h_n[-2], h_n[-1]], dim=-1) if self.lstm.bidirectional else h_n[-1]
        return self.head(self.drop(h)), None
