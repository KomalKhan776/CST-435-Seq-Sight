# Your walkthrough: from this zip to a graded submission

Everything that can be built without your accounts is already done: code, trained models, tests, report draft.
What is left needs your own GitHub, Supabase, Render and Streamlit accounts and your voice. Do the steps in order;
each one says how you know it worked. Budget about 2 to 3 hours, mostly waiting on training and builds.

## Step 1. Run it on your computer (one click)

1. Install **Python 3.12** from python.org and tick **"Add python.exe to PATH"** in the installer.
2. Unzip `seq-sight.zip` (right-click → Extract All; do not run it from inside the zip).
3. Open the `seq-sight` folder and **double-click `run_local.bat`**.
   * First run: it creates `.venv` and installs everything (5-10 minutes, one time only).
   * Then it starts the API and the app and opens **http://localhost:8501** in your browser.
   * Keep the black window open while you use the app; close it (or press Ctrl+C) to stop.
4. **Works when:** the Try It tab returns a prediction with a word heatmap.

In VS Code instead: File → Open Folder → `seq-sight`, open a terminal and run `python run_local.py`
(after the first `run_local.bat` has installed the packages, use `.venv\Scripts\python run_local.py`).

To run the tests: `.venv\Scripts\python -m pytest` from the `seq-sight` folder.

## Step 2. Put it on GitHub (10 min)

```bash
git init && git add . && git commit -m "Seq-Sight: forked from the Topic 4 three-cloud template"
git branch -M main
git remote add origin https://github.com/<you>/seq-sight.git     # create the empty repo on github.com first
git push -u origin main
```
**Works when:** the Actions tab shows a green CI run. Make the repo public (or add your instructor) before submitting.

## Step 3. Supabase (30-45 min, mostly training)

Follow `docs/DEPLOY.md` section 1. In short:
1. New project → copy the **Session pooler** connection string into `.env` as `DATABASE_URL`.
2. `python -m db.load` → **works when** it prints 22,500 / 2,500 / 25,000 rows.
3. `python -m api.training` (25-35 min) → **works when** it prints two lines with accuracy around 0.86 and two run ids.
   This is the step that makes "FastAPI's model was trained on rows read from Supabase" true for your project.
4. `python -m tests.make_reference` then `python -m db.make_readme_table`, then commit and push the changed
   `artifacts/`, `tests/fixtures/` and `README.md`.
5. Copy the project URL, anon key and project ref (Project Settings → API).

Numbers in the README report and model card were measured on my training run. After your retrain, compare them with
the new table in the README and adjust any number that moved (they usually move by under one percentage point).

## Step 4. Render (15 min)

`docs/DEPLOY.md` section 2: New → Blueprint → your repo → set `DATABASE_URL`.
**Works when:** `https://<service>.onrender.com/healthz` shows `"database":"ok"`.

## Step 5. Streamlit Cloud (10 min)

`docs/DEPLOY.md` section 3: main file `ui/app.py`, paste the three secrets.
**Works when:** the sidebar says "API online" and Recent Predictions shows your prediction from the Try It tab.

## Step 6. Fill in the README (10 min)

Replace every `TODO` at the top of `README.md` (GitHub, Streamlit, Render, Supabase ref, video) and the CI badge user
name. Read the Engineering Report once in your own voice and change anything you would not say yourself; it is your
individual report.

## Step 7. Record the video (30 min)

Use `docs/VIDEO_SCRIPT.md` (a 4-minute shot list). Open `/healthz` a minute before recording so Render is awake.
Upload (YouTube unlisted, or your school's video tool), paste the link into the README, push.

## Step 8. Submit

Submit the GitHub URL. Everything else (three URLs, Supabase ref, video, report, contribution statement) is in the README.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `db.load` fails with a connection error | use the **Session pooler** string (port 5432), not "Direct connection"; check the password |
| Render build runs out of memory or time | confirm `api/requirements.txt` still has the `--extra-index-url .../whl/cpu` line |
| Streamlit says "API asleep" | normal on the free tier; the first request wakes it within about a minute |
| Regression test fails after retraining | run `python -m tests.make_reference` and commit the fixture |
| "No module named api" | start with `run_local.bat` / `run_local.py`, which always run from the project root |
| First start sits at "Starting the API" | loading PyTorch takes up to a minute the first time; wait |
| Recent Predictions is empty | check `SUPABASE_URL` and `SUPABASE_ANON_KEY` in Streamlit secrets |
