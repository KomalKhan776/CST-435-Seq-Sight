"""Request-validation layer: input length and dtype."""
import pytest

from shared.tokenizer import MAX_LEN


def test_accepts_exactly_max_len_words(client):
    r = client.post("/predict", json={"text": " ".join(["fine"] * MAX_LEN)})
    assert r.status_code == 200
    assert r.json()["n_tokens"] == MAX_LEN


def test_rejects_more_than_max_len_words(client):
    r = client.post("/predict", json={"text": " ".join(["fine"] * (MAX_LEN + 1))})
    assert r.status_code == 422
    assert f"limit is {MAX_LEN}" in r.text


def test_rejects_too_many_characters(client):
    r = client.post("/predict", json={"text": "a" * 3001})
    assert r.status_code == 422


@pytest.mark.parametrize("text", ["", "   ", "!!! ???"])
def test_rejects_empty_or_wordless(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


@pytest.mark.parametrize("payload", [
    {"text": 123},                              # number, not a string (no silent coercion)
    {"text": ["good movie"]},                   # list
    {"text": None},
    {"text": "good", "model": "gpt"},           # unknown model
    {"text": "good", "share_tokens": "yes"},    # strict bool
    {"text": "good", "unexpected": 1},          # extra fields forbidden
    {},
])
def test_rejects_wrong_types(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_limits(client):
    assert client.post("/predict_batch", json={"texts": []}).status_code == 422
    assert client.post("/predict_batch", json={"texts": ["ok"] * 33}).status_code == 422
    bad = client.post("/predict_batch", json={"texts": ["good", " ".join(["x"] * (MAX_LEN + 1))]})
    assert bad.status_code == 422 and "texts[1]" in bad.text
    ok = client.post("/predict_batch", json={"texts": ["great film", "awful film"]})
    assert ok.status_code == 200 and len(ok.json()["predictions"]) == 2


def test_train_requires_token(client, monkeypatch):
    monkeypatch.delenv("TRAIN_TOKEN", raising=False)
    assert client.post("/train", json={}).status_code == 403
    monkeypatch.setenv("TRAIN_TOKEN", "secret")
    assert client.post("/train", json={}, headers={"X-Train-Token": "wrong"}).status_code == 401
    assert client.post("/train", json={"limit": 10}, headers={"X-Train-Token": "secret"}).status_code == 422
    # right token but no database configured in this fixture
    assert client.post("/train", json={}, headers={"X-Train-Token": "secret"}).status_code == 503
