"""Train the LSTM baseline and the self-attention model under the same budget, evaluate on the
test split, persist both runs to Supabase, and write the serving artifacts.

Matched conditions (the point of the comparison, budget in api/configs/default.yaml):
  * same rows, read from Supabase `sequences` (train / val / test splits)
  * same tokenizer + vocabulary (built on train only), same MAX_LEN truncation
  * same seed, batch order, batch size, optimizer, learning rate, epochs and early-stopping rule
  * near-equal parameter counts (shared 20k x 128 embedding; ~130-170k parameters in the sequence layer)

Usage:
  python -m api.training                    # reads DATABASE_URL, trains both, writes runs + artifacts
  python -m api.training --epochs 2 --limit 4000   # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from db.conn import connect, migrate  # noqa: E402
from models import REGISTRY  # noqa: E402
from models.predictor import ARTIFACTS, Predictor, save_checkpoint  # noqa: E402
from shared.tokenizer import MAX_LEN, Vocab, encode_text, pad_batch  # noqa: E402

CONFIG = Path(__file__).resolve().parent / "configs" / "default.yaml"


def load_config(path: Path = CONFIG) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text())


ILLUSTRATIVE = [
    "One of the best films I have seen this year. The acting is superb and the story kept me hooked until the very end.",
    "A boring, predictable mess. The dialogue is awful and I wanted my two hours back.",
    "The first half drags and the lead is miscast, but the final act is so moving that I ended up loving it.",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


SPLIT_SHARE = {"train": 0.45, "val": 0.05, "test": 0.5}


def fetch_rows(limit: int | None, url: str | None = None) -> dict[str, list[tuple[str, int]]]:
    """Read the corpus from Supabase `sequences`. With `limit`, read only ~limit rows (split proportionally)."""
    out: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    with connect(url) as conn:
        migrate(conn)
        for split in out:
            sql = "select review_text, label from public.sequences where split = %s order by id"
            params: tuple = (split,)
            if limit:
                sql += " limit %s"
                params += (max(20, int(limit * SPLIT_SHARE[split])),)
            out[split] = [(t, int(l)) for t, l in conn.execute(sql, params).fetchall()]
    if not out["train"]:
        raise RuntimeError("sequences table is empty - run `python -m db.load` first")
    return out


def make_batches(encoded: list[list[int]], labels: list[int], batch_size: int, seed: int, shuffle: bool):
    """Length-bucketed batches: shuffle, then sort inside pools of 50 batches so each batch has
    similar lengths (less padding). Identical order for both models because the seed is shared."""
    idx = list(range(len(encoded)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    pool = batch_size * 50
    batches = []
    for start in range(0, len(idx), pool):
        chunk = sorted(idx[start: start + pool], key=lambda i: len(encoded[i]))
        batches += [chunk[i: i + batch_size] for i in range(0, len(chunk), batch_size)]
    if shuffle:
        random.Random(seed + 1).shuffle(batches)
    return batches


def tensors(batch, encoded, labels, add_cls):
    ids, mask, lengths = pad_batch([encoded[i] for i in batch], add_cls=add_cls)
    return (torch.tensor(ids), torch.tensor(mask), torch.tensor(lengths),
            torch.tensor([labels[i] for i in batch]))


@torch.no_grad()
def predict_probs(model, encoded, labels, batch_size=256):
    model.eval()
    probs = np.zeros(len(encoded))
    for batch in make_batches(encoded, labels, batch_size, 0, shuffle=False):
        ids, mask, lengths, _ = tensors(batch, encoded, labels, model.uses_cls)
        logits, _ = model(ids, mask, lengths)
        probs[batch] = torch.softmax(logits, -1)[:, 1].numpy()
    return probs


def metrics_from_probs(probs: np.ndarray, y: np.ndarray) -> dict:
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    conf = np.where(pred == 1, probs, 1 - probs)
    bins = np.linspace(0.5, 1.0, 6)  # expected calibration error over 5 confidence bins
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if sel.any():
            ece += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return {"accuracy": float((pred == y).mean()), "f1": 2 * precision * recall / max(precision + recall, 1e-9),
            "precision": precision, "recall": recall, "ece": float(ece),
            "confident_wrong_rate": float(((conf >= 0.9) & (pred != y)).mean())}


def train_one(model_type: str, data: dict, vocab: Vocab, hp: dict) -> tuple[nn.Module, dict]:
    set_seed(hp["seed"])
    cfg = dict(hp["model_configs"][model_type])
    model = REGISTRY[model_type](vocab_size=len(vocab), **cfg)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    enc = {s: [encode_text(t, vocab, MAX_LEN)[1] for t, _ in rows] for s, rows in data.items()}
    lab = {s: [l for _, l in rows] for s, rows in data.items()}
    y_val = np.array(lab["val"])

    history, best_acc, best_state, bad = [], -1.0, None, 0
    t0 = time.time()
    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        te, total = time.time(), 0.0
        batches = make_batches(enc["train"], lab["train"], hp["batch_size"], hp["seed"] + epoch, shuffle=True)
        for batch in batches:
            ids, mask, lengths, y = tensors(batch, enc["train"], lab["train"], model.uses_cls)
            logits, _ = model(ids, mask, lengths)
            loss = loss_fn(logits, y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), hp["clip"])
            opt.step()
            total += loss.item() * len(batch)
        val = metrics_from_probs(predict_probs(model, enc["val"], lab["val"]), y_val)
        history.append({"epoch": epoch, "train_loss": total / len(enc["train"]), "val_accuracy": val["accuracy"],
                        "seconds": time.time() - te})
        print(f"[{model_type}] epoch {epoch} loss {history[-1]['train_loss']:.4f} "
              f"val_acc {val['accuracy']:.4f} ({history[-1]['seconds']:.0f}s)", flush=True)
        if val["accuracy"] > best_acc:
            best_acc, best_state, bad = val["accuracy"], {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    train_seconds = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()

    probs = predict_probs(model, enc["test"], lab["test"])
    y_test = np.array(lab["test"])
    test = metrics_from_probs(probs, y_test)
    lengths = np.array([len(e) for e in enc["test"]])
    by_len = {}
    for name, lo, hi in (("<=100", 0, 100), ("101-200", 101, 200), (">200", 201, 10**9)):
        sel = (lengths >= lo) & (lengths <= hi)
        if sel.any():
            by_len[name] = {"n": int(sel.sum()), "accuracy": float(((probs[sel] >= 0.5) == y_test[sel]).mean())}
    has_neg = np.array([any(w in t.split() for w in ("not", "no", "never", "isn't", "wasn't", "don't", "didn't"))
                        for t, _ in data["test"]])

    # Inference speed on a fixed batch (64 x MAX_LEN): the parallelism argument, measured.
    ids, mask, lens = pad_batch([[5] * MAX_LEN] * 64, add_cls=model.uses_cls)
    with torch.no_grad():
        model(torch.tensor(ids), torch.tensor(mask), torch.tensor(lens))
        ti = time.time()
        for _ in range(5):
            model(torch.tensor(ids), torch.tensor(mask), torch.tensor(lens))
    infer_ms = (time.time() - ti) / 5 * 1000

    metrics = {
        "test_accuracy": test["accuracy"], "test_f1": test["f1"], "test_precision": test["precision"],
        "test_recall": test["recall"], "test_ece": test["ece"], "test_confident_wrong_rate": test["confident_wrong_rate"],
        "best_val_accuracy": best_acc, "epochs_run": len(history), "train_seconds": train_seconds,
        "seconds_per_epoch": train_seconds / len(history), "infer_ms_batch64_len256": infer_ms,
        "accuracy_by_length": by_len,
        "accuracy_with_negation": float(((probs[has_neg] >= 0.5) == y_test[has_neg]).mean()) if has_neg.any() else None,
        "history": history, "n_train": len(enc["train"]), "n_val": len(enc["val"]), "n_test": len(enc["test"]),
    }
    return model, {"n_params": n_params, "metrics": metrics, "config": cfg, "test_probs": probs}


def build_examples(predictor: Predictor, data: dict, att_probs: np.ndarray, lstm_probs: np.ndarray) -> dict:
    illustrative = []
    for text in ILLUSTRATIVE:
        a = predictor.predict([text], "attention")[0]
        l = predictor.predict([text], "lstm")[0]
        illustrative.append({"text": text, "attention": a, "lstm": {k: l[k] for k in ("label", "p_positive", "confidence")}})

    y = np.array([l for _, l in data["test"]])
    conf = np.where(att_probs >= 0.5, att_probs, 1 - att_probs)
    wrong = np.where(((att_probs >= 0.5) != y) & (conf >= 0.9))[0]
    # prefer short reviews (readable in the gallery), one confidently-wrong case per direction if possible
    wrong = sorted(wrong, key=lambda i: len(data["test"][i][0]))
    picked, seen_dirs = [], set()
    for i in wrong:
        d = int(y[i])
        if d in seen_dirs and len(picked) < 2:
            continue
        picked.append(i); seen_dirs.add(d)
        if len(picked) == 3:
            break
    for i in wrong:
        if len(picked) == 3:
            break
        if i not in picked:
            picked.append(i)
    gallery = []
    for i in picked:
        text, label = data["test"][i]
        a = predictor.predict([text], "attention")[0]
        gallery.append({"text": text, "true_label": ["negative", "positive"][label], "attention": a,
                        "lstm": {"label": ["negative", "positive"][int(lstm_probs[i] >= 0.5)],
                                 "p_positive": float(lstm_probs[i])}})
    disagree = {
        "attention_wrong_lstm_right": int((((att_probs >= 0.5) != y) & ((lstm_probs >= 0.5) == y)).sum()),
        "lstm_wrong_attention_right": int((((lstm_probs >= 0.5) != y) & ((att_probs >= 0.5) == y)).sum()),
        "both_wrong": int((((lstm_probs >= 0.5) != y) & ((att_probs >= 0.5) != y)).sum()),
    }
    return {"illustrative": illustrative, "failure_gallery": gallery, "disagreement": disagree,
            "n_confident_wrong_attention": int(len(wrong))}


def persist_runs(runs: dict, use_db: bool, serving: bool = True) -> None:
    """Insert run rows. serving=False records an experiment without changing which run the API serves."""
    if not use_db:
        return
    with connect() as conn:
        if serving:
            conn.execute("update public.runs set is_serving = false where is_serving")
        for r in runs.values():
            conn.execute(
                "insert into public.runs (id, model_type, hyperparameters, headline_metric, headline_value, metrics,"
                " examples, n_params, seed, is_serving) values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (r["id"], r["model_type"], json.dumps(r["hyperparameters"]), "test_accuracy",
                 r["metrics"]["test_accuracy"], json.dumps(r["metrics"]), json.dumps(r["examples"]),
                 r["n_params"], r["seed"], serving))


def run_rows(results: dict, hp: dict, examples: dict, source: str) -> dict:
    runs = {}
    for model_type, res in results.items():
        runs[model_type] = {
            "id": str(uuid.uuid4()), "model_type": model_type, "n_params": res["n_params"], "seed": hp["seed"],
            "hyperparameters": {**{k: v for k, v in hp.items() if k != "model_configs"}, **res["config"],
                                "source": source},
            "metrics": res["metrics"], "examples": examples if model_type == "attention" else {},
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    return runs


def train_subset(limit: int, epochs: int, seed: int | None = None) -> dict:
    """What POST /train runs on Render: read `limit` rows from Supabase, train both models under the shared
    config, and write both run rows (not serving: the served models come from the full CLI run, because the
    full corpus does not fit a free 512 MB instance)."""
    hp = load_config()
    hp.update(epochs=epochs, max_len=MAX_LEN)
    if seed is not None:
        hp["seed"] = seed
    data = fetch_rows(limit)
    vocab = Vocab.build((t for t, _ in data["train"]), max_size=hp["vocab_size"])
    results = {}
    for model_type in ("lstm", "attention"):
        _, res = train_one(model_type, data, vocab, hp)
        res.pop("test_probs")
        results[model_type] = res
    runs = run_rows(results, hp, {}, source=f"api /train subset of {sum(len(v) for v in data.values())} rows")
    persist_runs(runs, use_db=True, serving=False)
    return {t: {"run_id": r["id"], "test_accuracy": r["metrics"]["test_accuracy"], "test_f1": r["metrics"]["test_f1"],
                "train_seconds": r["metrics"]["train_seconds"]} for t, r in runs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=CONFIG)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only ~N rows in total (smoke tests)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", type=Path, default=ARTIFACTS)
    ap.add_argument("--no-persist", action="store_true", help="skip writing runs to the database")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    hp = load_config(args.config)
    if args.epochs is not None:
        hp["epochs"] = args.epochs
    if args.seed is not None:
        hp["seed"] = args.seed
    hp["max_len"] = MAX_LEN
    data = fetch_rows(args.limit)
    print({k: len(v) for k, v in data.items()})
    vocab = Vocab.build((t for t, _ in data["train"]), max_size=hp["vocab_size"])
    args.out.mkdir(parents=True, exist_ok=True)
    vocab.save(args.out / "vocab.json")

    trained, results = {}, {}
    for model_type in ("lstm", "attention"):
        model, res = train_one(model_type, data, vocab, hp)
        save_checkpoint(model, res["config"], args.out / f"{model_type}.pt")
        trained[model_type], results[model_type] = model, res

    predictor = Predictor(args.out, models=trained, vocab=vocab)
    examples = build_examples(predictor, data, results["attention"]["test_probs"], results["lstm"]["test_probs"])
    for res in results.values():
        res.pop("test_probs")
    runs = run_rows(results, hp, examples, source="cli full corpus")
    persist_runs(runs, use_db=not args.no_persist)
    (args.out / "runs.json").write_text(json.dumps(runs, indent=1))
    for t, r in runs.items():
        m = r["metrics"]
        print(f"{t:9s} acc {m['test_accuracy']:.4f} f1 {m['test_f1']:.4f} ece {m['test_ece']:.4f} "
              f"params {r['n_params']} {m['train_seconds']:.0f}s run {r['id']}")


if __name__ == "__main__":
    main()
