"""IMDB corpus access shared by db/load.py (writes it to Supabase) and the tests.

Source: the Keras-hosted copy of the Large Movie Review Dataset (Maas et al., 2011),
https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz + imdb_word_index.json.
Reviews are rebuilt from word ids, so they are lowercased with punctuation removed.
Splits: train 22,500 / val 2,500 (seeded shuffle of the official train half) / test 25,000.
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "positive"]
BASE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
CACHE = ROOT / ".cache"
VAL_FRACTION = 0.1
SPLIT_SEED = 42


def _fetch(name: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(BASE + name, path)
    return path


def build_rows(limit: int | None = None) -> list[tuple[str, int, str, int]]:
    data = np.load(_fetch("imdb.npz"), allow_pickle=True)
    inv = {v: k for k, v in json.loads(_fetch("imdb_word_index.json").read_text()).items()}

    def text(ids) -> str:
        return " ".join(inv[i] for i in ids if i in inv)

    idx = list(range(len(data["x_train"])))
    random.Random(SPLIT_SEED).shuffle(idx)
    n_val = int(len(idx) * VAL_FRACTION)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    test_idx = list(range(len(data["x_test"])))
    random.Random(SPLIT_SEED).shuffle(test_idx)
    if limit:
        frac = limit / (len(idx) + len(test_idx))
        train_idx = train_idx[: int(len(train_idx) * frac)]
        val_idx = val_idx[: max(1, int(len(val_idx) * frac))]
        test_idx = test_idx[: int(len(test_idx) * frac)]

    rows = []
    for split, ids, xs, ys in (("train", train_idx, data["x_train"], data["y_train"]),
                               ("val", val_idx, data["x_train"], data["y_train"]),
                               ("test", test_idx, data["x_test"], data["y_test"])):
        rows += [(text(xs[i]), int(ys[i]), split, int(i)) for i in ids]
    return rows


