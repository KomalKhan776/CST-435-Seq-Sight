"""HTTP access for the Streamlit app: the FastAPI service (Render) and Supabase REST (anon key).

Render's free tier puts the service to sleep after ~15 idle minutes; the first request then takes
30-60 s. `api()` retries with backoff and tells the user what is happening instead of crashing."""
from __future__ import annotations

import os
import time

import requests
import streamlit as st


def setting(name: str, default: str = "") -> str:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml locally
        pass
    return os.getenv(name, default)


API_URL = setting("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = setting("SUPABASE_URL").rstrip("/")
SUPABASE_ANON_KEY = setting("SUPABASE_ANON_KEY")


class ApiUnavailable(RuntimeError):
    pass


def api(method: str, path: str, json: dict | None = None, wait_s: float = 75, quiet: bool = False):
    deadline = time.time() + wait_s
    delay, status, last = 2.0, None, None
    while True:
        try:
            r = requests.request(method, API_URL + path, json=json, timeout=30)
            if r.status_code in (502, 503, 504):
                raise requests.ConnectionError(f"HTTP {r.status_code} (service starting)")
            if status:
                status.update(label="API is awake", state="complete")
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            last = e
            if time.time() + delay > deadline:
                if status:
                    status.update(label="API did not respond", state="error")
                raise ApiUnavailable(f"Could not reach the API at {API_URL} ({last}).") from e
            if status is None and not quiet:
                status = st.status("Waking up the API. Render's free tier sleeps when idle, "
                                   "so the first request can take up to a minute...")
            time.sleep(delay)
            delay = min(delay * 1.5, 10)


@st.cache_data(ttl=60, show_spinner=False)
def health() -> dict | None:
    try:
        return requests.get(API_URL + "/healthz", timeout=4).json()
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def runs() -> list[dict]:
    """Latest run per model. Supabase (anon, read-only) first because it never sleeps; the API otherwise."""
    if supabase_enabled():
        try:
            rows = supabase_get("runs", {"select": "*", "order": "is_serving.desc,created_at.desc", "limit": "50"})
            latest: dict = {}
            for r in rows:
                latest.setdefault(r["model_type"], r)
            if latest:
                return list(latest.values())
        except Exception:  # noqa: BLE001
            pass
    try:
        r = api("GET", "/runs", wait_s=20, quiet=True)
        if r.ok:
            return r.json()
    except ApiUnavailable:
        pass
    return []


def supabase_enabled() -> bool:
    return bool(SUPABASE_URL and SUPABASE_ANON_KEY)


def supabase_get(table: str, params: dict) -> list[dict]:
    headers = {"apikey": SUPABASE_ANON_KEY, "Authorization": f"Bearer {SUPABASE_ANON_KEY}"}
    r = requests.get(f"{SUPABASE_URL}/rest/v1/{table}", params=params, headers=headers, timeout=15)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=15, show_spinner=False)
def recent_predictions(limit: int = 200, wake: bool = False) -> tuple[list[dict], str]:
    """Returns (rows, source). Reads Supabase with the anon key (RLS allows SELECT only)."""
    if supabase_enabled():
        rows = supabase_get("predictions", {
            "select": "id,created_at,input_hash,predicted_value_or_label,confidence,uncertain,n_tokens,"
                      "latency_ms,served_by_run_id,attention_vector_json,runs(model_type)",
            "order": "created_at.desc", "limit": str(limit)})
        for r in rows:
            r["model_type"] = (r.pop("runs") or {}).get("model_type")
        return rows, "Supabase (anon key, read-only)"
    if not wake and health() is None:
        raise ApiUnavailable("The API is asleep. Use the button below to wake it.")
    r = api("GET", f"/predictions?limit={limit}")
    r.raise_for_status()
    return r.json(), "API /predictions (Supabase secrets not set)"


def get_prediction(prediction_id: int) -> dict | None:
    """Any past prediction by id (Supabase anon read, or the API)."""
    if supabase_enabled():
        rows = supabase_get("predictions", {
            "select": "id,created_at,input_hash,predicted_value_or_label,confidence,uncertain,n_tokens,"
                      "latency_ms,served_by_run_id,attention_vector_json,runs(model_type)",
            "id": f"eq.{int(prediction_id)}"})
        for r in rows:
            r["model_type"] = (r.pop("runs") or {}).get("model_type")
        return rows[0] if rows else None
    r = api("GET", f"/predictions/{int(prediction_id)}")
    return r.json() if r.status_code == 200 else None
