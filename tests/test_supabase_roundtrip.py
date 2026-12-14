"""Round trip through the database: POST /predict must write a predictions row that joins to the
runs row of the model that served it, with the attention vector and no raw text."""
import os

import psycopg


def test_predict_logs_row_joined_to_run(db_client):
    text = "An unforgettable, beautifully shot film with a brilliant cast."
    r = db_client.post("/predict", json={"text": text, "model": "attention"})
    assert r.status_code == 200
    body = r.json()
    assert body["logged"] is True and body["prediction_id"] is not None

    with psycopg.connect(os.environ["DATABASE_URL"], prepare_threshold=None) as conn:
        row = conn.execute(
            "select p.input_hash, p.predicted_value_or_label, p.attention_vector_json, p.n_tokens,"
            " r.id::text, r.model_type, r.headline_value"
            " from public.predictions p join public.runs r on r.id = p.served_by_run_id where p.id = %s",
            (body["prediction_id"],)).fetchone()
    assert row is not None, "prediction row missing or not joined to a runs row"
    h, label, attn, n_tokens, run_id, model_type, headline = row
    assert h == body["input_hash"] and label == body["label"]
    assert run_id == body["run_id"] and model_type == "attention" and 0 < headline <= 1
    assert len(attn["cls"]) == n_tokens + 1 and len(attn["matrix"]) == n_tokens + 1
    assert attn["tokens"] is None                       # privacy default: words not stored
    assert text.lower() not in str(row).lower()          # raw text never stored


def test_share_tokens_opt_in_and_recent_predictions(db_client):
    body = db_client.post("/predict", json={"text": "dull and slow", "share_tokens": True}).json()
    recent = db_client.get("/predictions?limit=5").json()
    mine = next(p for p in recent if p["id"] == body["prediction_id"])
    assert mine["attention_vector_json"]["tokens"] == ["dull", "and", "slow"]
    assert mine["model_type"] == "attention"


def test_lstm_prediction_logs_without_attention(db_client):
    body = db_client.post("/predict", json={"text": "great fun", "model": "lstm"}).json()
    with psycopg.connect(os.environ["DATABASE_URL"], prepare_threshold=None) as conn:
        attn, mt = conn.execute(
            "select p.attention_vector_json, r.model_type from public.predictions p"
            " join public.runs r on r.id = p.served_by_run_id where p.id = %s", (body["prediction_id"],)).fetchone()
    assert attn is None and mt == "lstm"


def test_drilldown_fetches_any_past_prediction(db_client):
    pid = db_client.post("/predict", json={"text": "superb acting"}).json()["prediction_id"]
    for _ in range(3):
        db_client.post("/predict", json={"text": "filler review text"})
    row = db_client.get(f"/predictions/{pid}").json()
    assert row["id"] == pid and row["model_type"] == "attention"
    assert len(row["attention_vector_json"]["matrix"]) == 3


def test_train_endpoint_reads_supabase_and_writes_runs(db_client, monkeypatch):
    """POST /train pulls rows from `sequences` and writes one runs row per model (not serving)."""
    import random
    import time

    url = os.environ["DATABASE_URL"]
    with psycopg.connect(url, autocommit=True, prepare_threshold=None) as conn:
        if conn.execute("select count(*) from public.sequences").fetchone()[0] < 200:
            rng = random.Random(0)
            words = ["the", "film", "was", "a", "plot", "scene", "actor", "and"]
            rows = []
            for split, n in (("train", 160), ("val", 20), ("test", 60)):
                for i in range(n):
                    y = rng.randint(0, 1)
                    w = [rng.choice(words) for _ in range(10)] + ["great" if y else "awful"]
                    rng.shuffle(w)
                    rows.append((" ".join(w), y, split, 900000 + i))
            with conn.cursor() as cur:
                cur.executemany("insert into public.sequences (review_text, label, split, source_idx)"
                                " values (%s,%s,%s,%s) on conflict do nothing", rows)
        before = conn.execute("select count(*) from public.runs").fetchone()[0]

    monkeypatch.setenv("TRAIN_TOKEN", "secret")
    job = db_client.post("/train", json={"limit": 200, "epochs": 1}, headers={"X-Train-Token": "secret"})
    assert job.status_code == 202
    job_id = job.json()["job_id"]
    for _ in range(240):
        status = db_client.get(f"/train/{job_id}").json()
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert status["status"] == "done", status
    with psycopg.connect(url, prepare_threshold=None) as conn:
        rows = conn.execute("select model_type, is_serving, hyperparameters->>'source' from public.runs"
                            " where id = any(%s::uuid[])",
                            ([status["result"][t]["run_id"] for t in ("lstm", "attention")],)).fetchall()
        after = conn.execute("select count(*) from public.runs").fetchone()[0]
    assert sorted(r[0] for r in rows) == ["attention", "lstm"]
    assert all(r[1] is False and r[2].startswith("api /train") for r in rows)
    assert after == before + 2
    # the served models are unchanged
    assert {r["model_type"]: r["is_serving"] for r in db_client.get("/runs").json()} == {"lstm": True, "attention": True}
