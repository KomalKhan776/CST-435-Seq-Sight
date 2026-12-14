# Product presentation: 4-minute screencast plan

Record at 1080p with the Streamlit app, the Render `/docs` page and the Supabase table editor open in tabs.
Wake the Render service (open `/healthz`) a minute before recording. Times are targets; stay between 3 and 5 minutes.

| Time | Screen | What to say (the rubric item it covers) |
|---|---|---|
| 0:00-0:20 | README pitch | "I'm Saadat. Seq-Sight scores free-text survey answers for a campus operations team and shows which words drove each score. Every prediction is logged for a weekly review. I built it on my own." |
| 0:20-0:50 | README architecture diagram | Three clouds: Streamlit Cloud UI → FastAPI on Render (model + tokenizer) → Supabase Postgres (corpus, runs, predictions). Training read the 50,000 IMDB rows from Supabase and wrote both run rows back. |
| 0:50-1:30 | **Concepts** tab | Walk the derivation: Q, K, V; Var(q·k) = d_k; dividing by √d_k keeps scores at unit variance; show the saturation chart and the worked 3-word example; point at the recurrent vs. attention table (O(n) sequential steps vs. O(1), path length). |
| 1:30-2:20 | **Try It** tab | Score the "Positive" example, then the "Mixed / contrast" one. Read the `<cls>` heatmap: which words got the weight. Open the full matrix. Mention that input over 256 words is rejected by the validation layer (show a 422 in Render `/docs` if time allows). |
| 2:20-2:50 | **Recent Predictions** + Supabase table editor | Show the new row: hash only, attention vector JSON, `served_by_run_id`. Pick it in the drilldown. Explain the privacy default (words stored only with opt-in). |
| 2:50-3:25 | **Baseline vs. Attention** | Both models trained with the same rows, seed, budget. Read the two concrete differences (accuracy/F1 and calibration, speed per epoch and inference time) and connect each to the architecture. |
| 3:25-3:50 | **Failure Gallery** | One confidently-wrong case: why a single attention head misses negation / contrast; why confidence ≠ correctness; the 65% "uncertain" guardrail. |
| 3:50-4:20 | **Model Card**, then terminal running `pytest -v` and the green GitHub Actions run | Tests: input length, attention shape, frozen regression input, Supabase round trip, hand-written attention vs. reference. |
| 4:20-4:40 | README contribution section | "As the sole author I did every task: ... " (read 3-4 bullets). Close with the Proverbs 27:1 point: the product shows its uncertainty instead of hiding it. |
