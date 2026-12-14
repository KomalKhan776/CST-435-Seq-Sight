"""Regression test on a frozen reference input: the served model must not drift silently.
If you retrain on purpose, regenerate the fixture with `python -m tests.make_reference`."""
import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "reference.json"


@pytest.mark.parametrize("case", json.loads(FIXTURE.read_text())["cases"], ids=lambda c: c["model"] + ":" + c["text"][:20])
def test_frozen_reference(client, case):
    r = client.post("/predict", json={"text": case["text"], "model": case["model"]}).json()
    assert r["label"] == case["label"]
    assert r["p_positive"] == pytest.approx(case["p_positive"], abs=1e-4)
    assert r["tokens"] == case["tokens"]
    if case["model"] == "attention":
        assert r["attention"]["cls"] == pytest.approx(case["cls"], abs=1e-4)


def test_fixture_matches_served_runs(client):
    runs = client.get("/version").json()["runs"]
    assert json.loads(FIXTURE.read_text())["runs"] == runs
