"""Load trained artifacts and run inference. Used by the API, the training script (to build the
illustrative examples / failure gallery) and the tests."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from models import REGISTRY
from shared.tokenizer import MAX_LEN, Vocab, encode_text, pad_batch

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
LABELS = ["negative", "positive"]
UNCERTAIN_BELOW = 0.65  # confidence under this is flagged "uncertain - route to a human"


def save_checkpoint(model: torch.nn.Module, config: dict, path: Path) -> None:
    torch.save({"config": config, "state_dict": model.state_dict()}, path)


def load_model(model_type: str, vocab_size: int, artifacts: Path = ARTIFACTS) -> torch.nn.Module:
    ckpt = torch.load(artifacts / f"{model_type}.pt", map_location="cpu", weights_only=True)
    model = REGISTRY[model_type](vocab_size=vocab_size, **ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


class Predictor:
    def __init__(self, artifacts: Path = ARTIFACTS, models: dict | None = None, vocab: Vocab | None = None):
        self.artifacts = Path(artifacts)
        self.vocab = vocab or Vocab.load(self.artifacts / "vocab.json")
        self.models = models or {t: load_model(t, len(self.vocab), self.artifacts) for t in REGISTRY}
        meta_path = self.artifacts / "runs.json"
        self.runs = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def run_id(self, model_type: str) -> str | None:
        return self.runs.get(model_type, {}).get("id")

    @torch.no_grad()
    def predict(self, texts: list[str], model_type: str = "attention") -> list[dict]:
        model = self.models[model_type]
        encoded = [encode_text(t, self.vocab, MAX_LEN) for t in texts]
        ids, mask, lengths = pad_batch([e[1] for e in encoded], add_cls=model.uses_cls)
        logits, attn = model(torch.tensor(ids), torch.tensor(mask), torch.tensor(lengths))
        probs = torch.softmax(logits, dim=-1)
        out = []
        for i, (tokens, _) in enumerate(encoded):
            p_pos = float(probs[i, 1])
            label = int(p_pos >= 0.5)
            conf = p_pos if label else 1 - p_pos
            item = {
                "label": LABELS[label],
                "p_positive": round(p_pos, 6),
                "confidence": round(conf, 6),
                "uncertain": conf < UNCERTAIN_BELOW,
                "tokens": tokens,
                "n_tokens": len(tokens),
                "model_type": model_type,
                "attention": None,
            }
            if attn is not None:
                n = lengths[i]  # includes <cls>
                matrix = attn[i, :n, :n]
                item["attention"] = {
                    "labels": ["<cls>"] + tokens,
                    "matrix": [[round(float(v), 5) for v in row] for row in matrix],
                    # row 0 = what the <cls> query (the classifier's input) attended to
                    "cls": [round(float(v), 5) for v in matrix[0]],
                }
            out.append(item)
        return out
