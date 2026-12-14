"""Tokenization, vocabulary and padding/masking shared by training, the API and tests.

Pipeline (documented in docs/DATASET_CARD.md):
  1. lowercase
  2. replace HTML line breaks (<br />) with spaces, drop the stray "br" tokens they leave behind
  3. keep only runs of [a-z0-9'] as tokens (punctuation is a separator)
  4. map tokens to ids with a frequency-ranked vocabulary built on the TRAIN split only
  5. truncate to MAX_LEN, pad with <pad>=0 and return a boolean mask (True = real token)

The attention model prepends a <cls> token; the LSTM does not (it uses packed sequences instead).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"
SPECIALS = [PAD, UNK, CLS]
PAD_ID, UNK_ID, CLS_ID = 0, 1, 2

MAX_LEN = 256  # max review tokens the models (and the API validation layer) accept

_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9']+")


def normalize(text: str) -> str:
    """Canonical form of a text; also what the privacy hash is computed on."""
    text = _BR.sub(" ", text.lower())
    return " ".join(tokenize_normalized(text))


def tokenize_normalized(text: str) -> list[str]:
    toks = [t.strip("'") for t in _TOKEN.findall(text)]
    return [t for t in toks if t and t != "br"]


def tokenize(text: str) -> list[str]:
    return tokenize_normalized(_BR.sub(" ", text.lower()))


@dataclass
class Vocab:
    itos: list[str] = field(default_factory=lambda: list(SPECIALS))

    def __post_init__(self) -> None:
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, texts: Iterable[str], max_size: int = 20000, min_freq: int = 2) -> "Vocab":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(tokenize(t))
        words = [w for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_freq]
        return cls(list(SPECIALS) + words[: max_size - len(SPECIALS)])

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi.get(t, UNK_ID) for t in tokens]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}))

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text())["itos"])


def encode_text(text: str, vocab: Vocab, max_len: int = MAX_LEN) -> tuple[list[str], list[int]]:
    """Tokens (as the model sees them, truncated) and their ids."""
    toks = tokenize(text)[:max_len]
    return toks, vocab.encode(toks)


def pad_batch(seqs: Sequence[Sequence[int]], add_cls: bool = False, pad_to: int | None = None):
    """Right-pad id sequences. Returns (ids, mask, lengths) as plain lists.

    mask[i][j] is True for real tokens (including <cls>) and False for padding.
    lengths counts real tokens (including <cls> if added). Empty sequences get one <unk>
    so packed sequences never see length 0.
    """
    seqs = [list(s) if len(s) else [UNK_ID] for s in seqs]
    if add_cls:
        seqs = [[CLS_ID] + s for s in seqs]
    lengths = [len(s) for s in seqs]
    width = pad_to or max(lengths)
    ids = [s + [PAD_ID] * (width - len(s)) for s in seqs]
    mask = [[True] * n + [False] * (width - n) for n in lengths]
    return ids, mask, lengths
