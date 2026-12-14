"""Persistence for the API: Supabase Postgres when DATABASE_URL is set, in-memory otherwise.

The in-memory fallback keeps the service usable for local demos and keeps predictions flowing if
the database is briefly unreachable; `logged: false` in the response tells the client."""
from __future__ import annotations

import json
import logging
import threading
from collections import deque
from datetime import datetime, timezone

from db.conn import database_url

log = logging.getLogger("seqsight.store")


class Store:
    def __init__(self, url: str | None = None):
        self.url = url if url is not None else database_url()
        self.pool = None
        self._mem: deque = deque(maxlen=500)
        self._mem_id = 0
        self._lock = threading.Lock()
        if self.url:
            from psycopg_pool import ConnectionPool
            self.pool = ConnectionPool(self.url, min_size=0, max_size=4, open=True, timeout=10,
                                       kwargs={"autocommit": True, "prepare_threshold": None})

    @property
    def enabled(self) -> bool:
        return self.pool is not None

    def ping(self) -> bool:
        if not self.pool:
            return False
        try:
            with self.pool.connection() as c:
                c.execute("select 1")
            return True
        except Exception as e:  # pragma: no cover - network failure path
            log.warning("db ping failed: %s", e)
            return False

    def ensure_runs(self, runs: dict) -> None:
        """Make sure the runs this server is serving exist (e.g. artifacts trained elsewhere)."""
        if not self.pool:
            return
        with self.pool.connection() as c:
            for r in runs.values():
                c.execute(
                    "insert into public.runs (id, model_type, hyperparameters, headline_metric, headline_value,"
                    " metrics, examples, n_params, seed, is_serving) values (%s,%s,%s,'test_accuracy',%s,%s,%s,%s,%s,true)"
                    " on conflict (id) do nothing",
                    (r["id"], r["model_type"], json.dumps(r["hyperparameters"]), r["metrics"]["test_accuracy"],
                     json.dumps(r["metrics"]), json.dumps(r.get("examples", {})), r["n_params"], r["seed"]))

    def log_prediction(self, row: dict) -> tuple[int | None, bool]:
        if self.pool:
            try:
                with self.pool.connection() as c:
                    pid = c.execute(
                        "insert into public.predictions (input_hash, predicted_value_or_label, confidence,"
                        " attention_vector_json, served_by_run_id, n_tokens, uncertain, latency_ms)"
                        " values (%s,%s,%s,%s,%s,%s,%s,%s) returning id",
                        (row["input_hash"], row["label"], row["confidence"],
                         json.dumps(row["attention_vector_json"]) if row["attention_vector_json"] else None,
                         row["run_id"], row["n_tokens"], row["uncertain"], row["latency_ms"])).fetchone()[0]
                return pid, True
            except Exception as e:
                log.error("could not log prediction: %s", e)
        with self._lock:
            self._mem_id += 1
            self._mem.appendleft({**row, "id": self._mem_id, "created_at": datetime.now(timezone.utc).isoformat()})
            return (None if self.pool else self._mem_id), False

    def recent_predictions(self, limit: int, prediction_id: int | None = None) -> list[dict]:
        if self.pool and prediction_id is not None:
            with self.pool.connection() as c:
                cur = c.execute(
                    "select p.id, p.created_at, p.input_hash, p.predicted_value_or_label, p.confidence, p.uncertain,"
                    " p.n_tokens, p.latency_ms, p.attention_vector_json, p.served_by_run_id, r.model_type"
                    " from public.predictions p join public.runs r on r.id = p.served_by_run_id where p.id = %s",
                    (prediction_id,))
                cols = [d.name for d in cur.description]
                return [{k: (str(v) if k == "served_by_run_id" else v) for k, v in zip(cols, row)}
                        for row in cur.fetchall()]
        if self.pool:
            with self.pool.connection() as c:
                cur = c.execute(
                    "select p.id, p.created_at, p.input_hash, p.predicted_value_or_label, p.confidence, p.uncertain,"
                    " p.n_tokens, p.latency_ms, p.attention_vector_json, p.served_by_run_id, r.model_type"
                    " from public.predictions p join public.runs r on r.id = p.served_by_run_id"
                    " order by p.created_at desc limit %s", (limit,))
                cols = [d.name for d in cur.description]
                return [{k: (str(v) if k in ("served_by_run_id",) else v) for k, v in zip(cols, row)}
                        for row in cur.fetchall()]
        return [{"id": r["id"], "created_at": r["created_at"], "input_hash": r["input_hash"],
                 "predicted_value_or_label": r["label"], "confidence": r["confidence"], "uncertain": r["uncertain"],
                 "n_tokens": r["n_tokens"], "latency_ms": r["latency_ms"],
                 "attention_vector_json": r["attention_vector_json"], "served_by_run_id": r["run_id"],
                 "model_type": r["model_type"]} for r in list(self._mem)
                if prediction_id is None or r["id"] == prediction_id][:limit]

    def runs(self, fallback: dict) -> list[dict]:
        if self.pool:
            try:
                with self.pool.connection() as c:
                    cur = c.execute(
                        "select distinct on (model_type) id, model_type, hyperparameters, headline_metric, headline_value,"
                        " metrics, examples, n_params, seed, is_serving, created_at from public.runs"
                        " order by model_type, is_serving desc, created_at desc")
                    cols = [d.name for d in cur.description]
                    rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                    for r in rows:
                        r["id"] = str(r["id"])
                    if rows:
                        return rows
            except Exception as e:
                log.error("could not read runs: %s", e)
        return [{**r, "headline_metric": "test_accuracy", "headline_value": r["metrics"]["test_accuracy"],
                 "is_serving": True} for r in fallback.values()]
