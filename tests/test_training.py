"""Training loop: both models train under the shared config, learn a toy signal, and report metrics."""
import random

import numpy as np

from api.training import load_config, make_batches, metrics_from_probs, train_one
from shared.tokenizer import Vocab


def toy_data(n, seed):
    rng = random.Random(seed)
    filler = ["the", "film", "was", "a", "and", "plot", "actor", "scene"]
    rows = []
    for _ in range(n):
        label = rng.randint(0, 1)
        words = [rng.choice(filler) for _ in range(rng.randint(4, 20))]
        words.insert(rng.randrange(len(words)), "great" if label else "awful")
        rows.append((" ".join(words), label))
    return rows


def test_config_matches_budget_for_both_models():
    hp = load_config()
    assert set(hp["model_configs"]) == {"lstm", "attention"}
    assert hp["model_configs"]["lstm"]["d_model"] == hp["model_configs"]["attention"]["d_model"]


def test_batches_identical_for_both_models():
    enc = [[1] * n for n in range(1, 200)]
    a = make_batches(enc, [0] * len(enc), 16, seed=5, shuffle=True)
    b = make_batches(enc, [0] * len(enc), 16, seed=5, shuffle=True)
    assert a == b and sorted(i for bt in a for i in bt) == list(range(len(enc)))


def test_metrics_from_probs():
    m = metrics_from_probs(np.array([0.9, 0.2, 0.7, 0.4]), np.array([1, 0, 0, 1]))
    assert m["accuracy"] == 0.5 and 0 <= m["ece"] <= 1 and m["f1"] == 0.5


def test_both_models_learn_toy_task():
    data = {"train": toy_data(600, 0), "val": toy_data(100, 1), "test": toy_data(200, 2)}
    vocab = Vocab.build((t for t, _ in data["train"]), min_freq=1)
    hp = load_config()
    hp.update(epochs=4, patience=4, batch_size=32, lr=5e-3)
    hp["model_configs"] = {"lstm": {"d_model": 16, "hidden": 16, "dropout": 0.0},
                           "attention": {"d_model": 16, "d_ff": 32, "dropout": 0.0, "max_len": 300}}
    for model_type in ("lstm", "attention"):
        _, res = train_one(model_type, data, vocab, hp)
        assert res["metrics"]["test_accuracy"] > 0.9, model_type
        assert len(res["metrics"]["history"]) >= 1
