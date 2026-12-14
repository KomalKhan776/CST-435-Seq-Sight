"""Smoke tests for /healthz, /version, /classes, /runs and /predictions."""
from shared.tokenizer import MAX_LEN


def test_healthz_ok(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["model_loader"] is True
    assert body["models_loaded"] == ["attention", "lstm"]


def test_version_reports_models_and_torch(client):
    v = client.get("/version").json()
    assert "torch_version" in v and "git_sha" in v
    assert v["max_tokens"] == MAX_LEN
    assert set(v["runs"]) == {"lstm", "attention"}


def test_classes_lists_labels(client):
    assert client.get("/classes").json() == {"classes": ["negative", "positive"], "n_classes": 2}


def test_runs_lists_both_models_with_metrics(client):
    runs = client.get("/runs").json()
    assert {r["model_type"] for r in runs} == {"lstm", "attention"}
    for r in runs:
        assert 0.5 < r["headline_value"] <= 1 and "test_f1" in r["metrics"]


def test_predictions_returns_recent_rows(client):
    client.post("/predict", json={"text": "a good film"})
    rows = client.get("/predictions?limit=5").json()
    assert rows and rows[0]["predicted_value_or_label"] in {"positive", "negative"}
    assert client.get("/predictions?limit=0").status_code == 422


def test_any_past_prediction_by_id(client):
    pid = client.post("/predict", json={"text": "a dull film"}).json()["prediction_id"]
    row = client.get(f"/predictions/{pid}").json()
    assert row["id"] == pid and len(row["attention_vector_json"]["cls"]) == 4
    assert client.get("/predictions/999999").status_code == 404
