"""Regenerate tests/fixtures/reference.json from the current artifacts (only after a deliberate retrain)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.predictor import Predictor  # noqa: E402

TEXTS = ["The acting was wonderful and the plot kept me guessing until the last scene.",
         "I have rarely been this bored; the jokes fall flat and the ending is lazy."]

p = Predictor()
cases = []
for model in ("attention", "lstm"):
    for t in TEXTS:
        r = p.predict([t], model)[0]
        c = {"text": t, "model": model, "label": r["label"], "p_positive": r["p_positive"], "tokens": r["tokens"]}
        if r["attention"]:
            c["cls"] = r["attention"]["cls"]
        cases.append(c)
out = Path(__file__).parent / "fixtures" / "reference.json"
out.write_text(json.dumps({"runs": {t: p.run_id(t) for t in p.models}, "cases": cases}, indent=1))
print("wrote", out)
