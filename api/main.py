"""Seq-Sight FastAPI service (deployed on Render.com).

Endpoints
  POST /predict        one text -> label, confidence, attention matrix; logged to Supabase
  POST /predict_batch  up to 32 texts
  GET  /predictions    recent predictions (joined to the run that served them)
  GET  /predictions/{id}  any past prediction with its attention vector
  GET  /runs           latest run per model type, with metrics and examples
  POST /train          retrain both models on a Supabase subset (token-protected, background)
  GET  /train/{job_id} status of a training job
  GET  /classes        the labels the model predicts over
  GET  /healthz        liveness + model/db status
  GET  /version        service + model versions
"""
from __future__ import annotations

import logging
import hmac
import os
import re
import sys
import threading
import uuid
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shared.schemas import (MAX_BATCH, MAX_CHARS, BatchRequest, BatchResponse, PredictRequest, PredictResponse,
                            TrainRequest)  # noqa: E402
from api.db import Store  # noqa: E402
from api.training import train_subset  # noqa: E402
from models.predictor import ARTIFACTS, LABELS, Predictor  # noqa: E402
from shared.privacy import input_hash  # noqa: E402
from shared.tokenizer import MAX_LEN  # noqa: E402

__version__ = "1.0.0"
log = logging.getLogger("seqsight.api")
STATE: dict = {}


def get_predictor() -> Predictor:
    if "predictor" not in STATE:
        STATE["predictor"] = Predictor(Path(os.getenv("ARTIFACTS_DIR", ARTIFACTS)))
    return STATE["predictor"]


def get_store() -> Store:
    if "store" not in STATE:
        STATE["store"] = Store()
        try:
            STATE["store"].ensure_runs(get_predictor().runs)
        except Exception as e:
            log.error("could not register runs: %s", e)
    return STATE["store"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_predictor()
    get_store()
    yield


app = FastAPI(title="Seq-Sight", version=__version__, lifespan=lifespan,
              description="IMDB-trained sentiment scoring with self-attention explanations and an audit trail.")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _serve(texts: list[str], model_type: str, share_tokens: bool) -> list[PredictResponse]:
    predictor, store = get_predictor(), get_store()
    t0 = time.perf_counter()
    results = predictor.predict(texts, model_type)
    latency = (time.perf_counter() - t0) * 1000 / len(texts)
    run_id = predictor.run_id(model_type)
    out = []
    for text, r in zip(texts, results):
        h = input_hash(text)
        attn_json = None
        if r["attention"] is not None:
            attn_json = {"cls": r["attention"]["cls"], "matrix": r["attention"]["matrix"],
                         "tokens": r["tokens"] if share_tokens else None}
        pid, logged = store.log_prediction({
            "input_hash": h, "label": r["label"], "confidence": r["confidence"], "uncertain": r["uncertain"],
            "attention_vector_json": attn_json, "run_id": run_id, "n_tokens": r["n_tokens"],
            "latency_ms": latency, "model_type": model_type})
        out.append(PredictResponse(**{k: r[k] for k in ("label", "p_positive", "confidence", "uncertain",
                                                         "model_type", "n_tokens", "tokens", "attention")},
                                   run_id=run_id, input_hash=h, prediction_id=pid, logged=logged,
                                   latency_ms=round(latency, 2)))
    return out


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    return _serve([req.text], req.model, req.share_tokens)[0]


@app.post("/predict_batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> BatchResponse:
    return BatchResponse(predictions=_serve(req.texts, req.model, req.share_tokens))


@app.get("/predictions")
def predictions(limit: int = Query(50, ge=1, le=500)):
    try:
        return jsonable_encoder(get_store().recent_predictions(limit))
    except Exception as e:
        raise HTTPException(503, f"database unavailable: {e}") from e


@app.get("/predictions/{prediction_id}")
def prediction(prediction_id: int):
    """Any past prediction by id, with its attention vector (for the audit drilldown)."""
    try:
        rows = get_store().recent_predictions(1, prediction_id=prediction_id)
    except Exception as e:
        raise HTTPException(503, f"database unavailable: {e}") from e
    if not rows:
        raise HTTPException(404, "prediction not found")
    return jsonable_encoder(rows[0])


@app.get("/runs")
def runs():
    return jsonable_encoder(get_store().runs(get_predictor().runs))


JOBS: dict[str, dict] = {}
_TRAIN_LOCK = threading.Lock()


def _train_job(job_id: str, req: TrainRequest) -> None:
    JOBS[job_id]["status"] = "running"
    try:
        with _TRAIN_LOCK:
            JOBS[job_id]["result"] = train_subset(req.limit, req.epochs, req.seed)
        JOBS[job_id]["status"] = "done"
        STATE.pop("runs_cache", None)
    except Exception as e:  # noqa: BLE001
        JOBS[job_id].update(status="failed", error=str(e))
    JOBS[job_id]["finished_at"] = time.time()


@app.post("/train", status_code=202)
def train(req: TrainRequest, x_train_token: str | None = Header(None)):
    """Pull rows from Supabase, train the LSTM and the attention model under the shared config, and write both
    run rows. Runs in the background; poll GET /train/{job_id}. Needs the TRAIN_TOKEN header so strangers
    cannot burn the free instance's CPU."""
    expected = os.getenv("TRAIN_TOKEN")
    if not expected:
        raise HTTPException(403, "training is disabled (set TRAIN_TOKEN on the server)")
    if x_train_token is None or not hmac.compare_digest(x_train_token, expected):
        raise HTTPException(401, "missing or wrong X-Train-Token header")
    if not get_store().enabled:
        raise HTTPException(503, "no database configured")
    if any(j["status"] in ("queued", "running") for j in JOBS.values()):
        raise HTTPException(409, "a training job is already running")
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"job_id": job_id, "status": "queued", "request": req.model_dump(), "started_at": time.time()}
    threading.Thread(target=_train_job, args=(job_id, req), daemon=True).start()
    return JOBS[job_id]


@app.get("/train/{job_id}")
def train_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]


@app.get("/classes")
def classes():
    return {"classes": LABELS, "n_classes": len(LABELS)}


@app.get("/healthz")
def healthz():
    store = get_store()
    db_ok = store.ping() if store.enabled else False
    return {"status": "ok", "model_loader": bool(get_predictor().models), "supabase": db_ok,
            "models_loaded": sorted(get_predictor().models),
            "database": ("ok" if db_ok else "unreachable") if store.enabled else "not configured"}


def _project_ref() -> str | None:
    """Supabase project ref, from SUPABASE_URL or the pooler user name in DATABASE_URL."""
    url = os.getenv("SUPABASE_URL", "")
    if url.startswith("https://"):
        return url.split("//", 1)[1].split(".", 1)[0]
    m = re.search(r"postgres\.([a-z0-9]+):", os.getenv("DATABASE_URL", ""))
    return m.group(1) if m else None


@app.get("/version")
def version():
    p = get_predictor()
    return {"service": "seq-sight", "version": __version__,
            "git_sha": os.getenv("RENDER_GIT_COMMIT", "local")[:12],
            "torch_version": torch.__version__, "supabase_project_ref": _project_ref(),
            "variant": "B - IMDB sentiment", "max_tokens": MAX_LEN, "max_chars": MAX_CHARS, "max_batch": MAX_BATCH,
            "vocab_size": len(p.vocab), "runs": {t: p.run_id(t) for t in p.models}}
