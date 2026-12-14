# Deploying Seq-Sight to the three clouds

This follows Part E of the course template's TUTORIAL (Supabase → Render → Streamlit). One difference: the API
connects with the Supabase **Postgres connection string** (`DATABASE_URL`) instead of `SUPABASE_URL` +
`SUPABASE_SERVICE_KEY`, because loading 50,000 rows and generating the README table need SQL, which the REST client
cannot run. The Streamlit app still uses the anon key, exactly as in the template.

Order matters: Supabase first (the API and the app need its keys), then Render (the app needs its URL), then Streamlit Cloud.
Everything below uses free tiers. Total time: about 45 minutes, most of it waiting on training and the first Render build.

## 0. Local setup (once)

```bash
git clone https://github.com/<you>/seq-sight.git && cd seq-sight
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                     # fill in after step 1
```

## 1. Supabase (database: corpus, runs, predictions)

1. Create a project at <https://supabase.com/dashboard> (free plan). Save the database password.
2. **SQL Editor → New query**, paste `db/migrations/001_init.sql`, **Run**. (Or let step 3 run it for you.)
3. **Project Settings → Database → Connection string → URI**, choose the **Session pooler** (port 5432, works over IPv4).
   Put it in `.env` as `DATABASE_URL`, replacing `[YOUR-PASSWORD]`.
4. Load the corpus (about 2 minutes, 50,000 rows, ~65 MB):
   ```bash
   set -a; source .env; set +a          # Windows PowerShell: set the variables by hand
   python -m db.load
   ```
5. Train both models against Supabase and persist the runs (about 25-35 minutes on a laptop CPU):
   ```bash
   python -m api.training
   python -m tests.make_reference      # refresh the regression fixture for your new weights
   python -m db.make_readme_table      # rewrites the comparison table in README.md from SQL
   git add artifacts tests/fixtures README.md && git commit -m "Train on Supabase corpus" && git push
   ```
   If you keep the committed artifacts instead of retraining, the API registers their runs in Supabase on start-up.
6. **Project Settings → API**: copy the **Project URL**, the **anon public** key, and the **project reference**
   (the `xxxx` in `https://xxxx.supabase.co`). The anon key is safe in a browser app: row-level security only allows it
   to `SELECT` from `runs` and `predictions`, never to write, and never to read the corpus.

## 2. Render.com (FastAPI + model)

1. <https://dashboard.render.com> → **New → Blueprint** → connect the GitHub repo. Render reads `render.yaml`.
   (Manual alternative: **New → Web Service**, build `pip install -r api/requirements.txt`,
   start `uvicorn api.main:app --host 0.0.0.0 --port $PORT`, health check path `/healthz`.)
2. Set the `DATABASE_URL` environment variable to the same Supabase session-pooler URI. `HASH_PEPPER` is generated for you.
3. Wait for the first build (~5 min, it downloads CPU PyTorch). Check:
   `https://<service>.onrender.com/healthz` → `{"status":"ok", ..., "database":"ok"}` and `/docs` for the Swagger UI.
4. Prove the brief's "FastAPI pulls training rows from Supabase and writes the run row" on the live service
   (copy `TRAIN_TOKEN` from Render → Environment):
   ```bash
   curl -X POST https://<service>.onrender.com/train -H "X-Train-Token: <token>" \
        -H "Content-Type: application/json" -d '{"limit": 2000, "epochs": 2}'
   curl https://<service>.onrender.com/train/<job_id>        # repeat until "status": "done" (a few minutes)
   ```
   Two new rows appear in Supabase `runs` with `is_serving = false`; the served models stay the full-corpus ones.
5. Free instances sleep after 15 idle minutes and take 30-60 s to wake. The Streamlit app retries and shows a
   "waking up" message. Open `/healthz` a minute before you record your video.

## 3. Streamlit Community Cloud (UI)

1. <https://share.streamlit.io> → **Create app** → pick the repo, branch `main`, main file `ui/app.py`.
2. **Advanced settings → Python 3.12**, and **Secrets**:
   ```toml
   API_URL = "https://<service>.onrender.com"
   SUPABASE_URL = "https://<project-ref>.supabase.co"
   SUPABASE_ANON_KEY = "<anon public key>"
   ```
3. Deploy. The app installs `ui/requirements.txt` only (no PyTorch: all inference happens on Render).

## 4. GitHub Actions

`.github/workflows/ci.yml` runs on every push: it starts a Postgres 16 service, applies the same migration, and runs
the whole pytest suite including the database round trip. Add the CI badge to the README once the first run is green:
`![CI](https://github.com/<you>/seq-sight/actions/workflows/ci.yml/badge.svg)`.

To run the database tests against Supabase itself: `DATABASE_URL=<supabase uri> pytest tests/test_supabase.py -v`.

## 5. Fill in the README

Replace every `TODO` link at the top of `README.md`: GitHub, Streamlit, Render, Supabase project reference, video, report.

## Running everything locally

```bash
# terminal 1 (API; without DATABASE_URL it keeps predictions in memory)
uvicorn api.main:app --reload
# terminal 2 (UI)
streamlit run ui/app.py
# tests
pytest
```
