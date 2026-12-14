# Seq-Sight: sentiment scoring with attention explanations

![CI](https://github.com/TODO-USER/seq-sight/actions/workflows/ci.yml/badge.svg)

**CST-435 · Topic 4 · Product 4 · Variant B (IMDB sentiment) · Author: Komal Khan (individual submission)**

## Deliverables

| | Link |
|---|---|
| GitHub repository | TODO: `https://github.com/<user>/seq-sight` |
| Streamlit Cloud (UI) | TODO: `https://<app>.streamlit.app` |
| Render.com (API) | TODO: `https://<service>.onrender.com` (Swagger UI at `/docs`) |
| Supabase project reference | TODO: `<project-ref>` (`https://<project-ref>.supabase.co`) |
| Product presentation (video) | TODO: video link |
| Engineering report | [Engineering Report](#engineering-report) (in this README) |

## Pitch

The campus operations team collects thousands of free-text answers in student surveys and reads almost none of them.
Seq-Sight scores each answer as positive or negative, shows **which words drove the score**, says plainly when it is
unsure, and stores every prediction so the weekly review can audit what the model said and which model said it.

### Why variant B (sentiment) and not A (forecasting)

* The customer's question ("which words drove the result?") has a direct, readable answer in a word heatmap; hourly
  temperature attention is harder for a non-specialist to interpret.
* Variable-length text exercises the parts of sequence modelling the course stresses: tokenization, packed sequences
  for the LSTM, and padding masks for attention.
* Free text from students raises the privacy question (raw text vs. hash) that the audit trail must answer.

### Customer story

*Data story.* Dana runs the weekly operations review. After each event the survey export has 600 comments. Last
term the team skimmed the first page and missed a cluster of complaints about accessibility at one venue until a
formal complaint arrived. Dana does not need a sentiment number for its own sake; Dana needs to know which comments
to read first, why the tool thinks they are negative, and a record of what was scored so the review can be repeated.

*User stories.*
* As an **operations analyst**, I want to paste a survey comment and see its sentiment with the words that drove it,
  so that I can decide quickly whether it needs a human follow-up.
* As the **weekly review lead**, I want every prediction stored with the model version that made it, so that I can
  audit results and compare models over time.
* As a **student filling in the survey**, I want my words not to be stored by default, so that my feedback stays
  anonymous.
* As a **data scientist**, I want the LSTM and attention models compared under identical conditions, so that the
  choice of serving model is justified by evidence.

## Forked from the Topic 4 Three-Cloud template (Attend-It)

The repository keeps the template's layout and rules: `api/` (FastAPI on Render, the only writer), `ui/` (Streamlit,
a thin client with no torch), `shared/` (contract and data code used by both), `db/migrations/001_init.sql`,
`api/configs/default.yaml`, `render.yaml`, `MODEL_CARD.md`, RLS with an anon key that can only `SELECT`, "store
hashes, not raw payloads", and the template's test files (`test_healthz`, `test_schema`, `test_supabase_roundtrip`,
`test_training`). What changed for Seq-Sight:

| Aspect | Attend-It template | Seq-Sight |
|---|---|---|
| Data | synthetic trigger-token sequences, only parameters stored | 50,000 IMDB reviews stored in Supabase `sequences` |
| Models | LSTM + additive (Bahdanau) attention | packed BiLSTM baseline **and** a hand-written scaled dot-product self-attention model |
| Explanation | per-timestep weight vector | full (n+1)×(n+1) attention matrix plus the `<cls>` row |
| Training | `POST /train` on Render | `POST /train` on Render pulls a subset of rows from Supabase and writes run rows; the served models come from `python -m api.training` on the full 50k corpus (too big for Render's free 512 MB) |
| Tables | datasets · runs · run_artifacts · sequence_metadata | sequences · runs · predictions (with attention JSON) |
| Endpoints | /datasets /train /runs /predict /predict_sample /classes /healthz /version | /predict /predict_batch /predictions /predictions/{id} /runs /train /classes /healthz /version |
| UI tabs | Concepts, Train, Predict, Run History, Model Card | Concepts, Try It, Baseline vs. Attention, Recent Predictions, Failure Gallery, Model Card |
| DB access | supabase-py + service-role key | Postgres connection string (`DATABASE_URL`) for bulk `COPY` loading and SQL-generated tables |

## Architecture (three clouds)

```
 Streamlit Cloud (ui/)                  Render.com (api/)                         Supabase Postgres (db/)
 ┌────────────────────────┐  POST     ┌─────────────────────────────┐  insert  ┌───────────────────────────┐
 │ Concepts · Try It       │ /predict  │ FastAPI + PyTorch (CPU)     │ ───────▶ │ predictions (hash, label, │
 │ Baseline vs. Attention  │ ────────▶ │ validation layer            │          │   attention JSON, run id) │
 │ Recent Predictions ─────┼─anon key─▶│ tokenizer + both models     │          │ runs (model, hparams,     │
 │ Failure Gallery         │  (read)   │ /predict /predict_batch     │ ◀─────── │   metrics, examples)      │
 │ Model Card              │           │ /predictions /runs          │  runs    │ sequences (50k reviews)   │
 └────────────────────────┘           │ /healthz /version           │          └───────────────────────────┘
                                       └─────────────────────────────┘                 ▲ read rows / write runs
                                                                       api/training.py ┘
```

| Path | What it is |
|---|---|
| `db/migrations/001_init.sql` | `sequences`, `runs`, `predictions` tables, row-level security, `latest_runs` view |
| `db/load.py` | loads the 50,000 IMDB reviews into `sequences` with train/val/test splits |
| `shared/` | tokenizer, vocabulary, padding + masks, privacy hash (unit-tested) |
| `models/attention.py` | hand-written scaled dot-product attention, positional encoding, classifier |
| `models/lstm.py` | packed-sequence BiLSTM baseline |
| `api/training.py` | reads rows from Supabase, trains both models under one budget, persists runs |
| `api/` | FastAPI service |
| `ui/` | Streamlit UI |
| `tests/` | pytest suite (also run by GitHub Actions against a Postgres service) |
| `docs/` | [model card](MODEL_CARD.md), [dataset card](docs/DATASET_CARD.md), [deployment guide](docs/DEPLOY.md), [video plan](docs/VIDEO_SCRIPT.md), [step-by-step walkthrough](docs/WALKTHROUGH.md), [project explained](docs/PROJECT_EXPLAINED.md) |

## Results: Baseline vs. Attention

Both models: same Supabase rows, tokenizer, vocabulary, 256-token truncation, seed 13, batch order, AdamW at 2e-3,
6-epoch cap with best-validation checkpointing, and within 2% of each other in parameter count.

<!-- RESULTS:START -->
_Generated by `db/comparison.sql` against the runs table._

| model | test_accuracy_pct | test_f1 | test_ece | n_params | train_seconds | epochs | seed | run_id |
|---|---|---|---|---|---|---|---|---|
| lstm | 86.58 | 0.8633 | 0.0715 | 2733954 | 593 | 6 | 13 | 5562eb23 |
| attention | 86.07 | 0.8631 | 0.0918 | 2692994 | 280 | 6 | 13 | bda672d1 |
<!-- RESULTS:END -->

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/predict` | `{"text": str, "model": "attention"\|"lstm", "share_tokens": bool}` → label, confidence, `uncertain`, tokens, attention `{labels, matrix, cls}`, `run_id`, `prediction_id` |
| POST | `/predict_batch` | `{"texts": [str, ...]}` up to 32 |
| GET | `/predictions?limit=50` | recent predictions joined to their run |
| GET | `/predictions/{id}` | any past prediction with its attention vector (audit drilldown) |
| GET | `/runs` | latest run per model with metrics and examples |
| POST | `/train` | header `X-Train-Token`; `{"limit": 2000, "epochs": 2}` → pulls that many rows from Supabase, trains both models under the shared config, writes both `runs` rows (background job) |
| GET | `/train/{job_id}` | status and metrics of a training job |
| GET | `/healthz`, `/version` | status, database reachability, model run ids |

Validation: strict types (a number is not coerced to a string), unknown fields rejected, 1-3,000 characters,
1-256 words after tokenization, at most 32 texts per batch. Violations return HTTP 422 with the reason.

## Data persisted / not persisted

| Stored in Supabase | Not stored |
|---|---|
| `input_hash`: HMAC-SHA256 of the normalised text with a server-side secret | the raw text of any prediction request |
| label, confidence, `uncertain` flag | the user's IP address, user agent, or any account identifier |
| attention weights (`cls` row and full matrix) and the token count | the words themselves, **unless** the user ticks the opt-in box |
| serving run id (foreign key to `runs`), latency, timestamp | |
| the public IMDB corpus (`sequences`), not readable with the anon key | |

**Privacy statement.** Seq-Sight never writes a user's text to the database by default. A plain SHA-256 of a short
comment could be reversed by hashing likely phrases, so the hash is keyed with a secret held only by the API. The
Streamlit app reads with the anon key, which row-level security limits to `SELECT` on `runs` and `predictions`.
The audit trail can therefore count repeats and show what the model attended to, but it cannot reproduce what a
student wrote unless the student agreed.

## Running locally

**Windows:** double-click `run_local.bat` (first run installs everything, then the app opens at http://localhost:8501).
**Any OS:** `pip install -r requirements-dev.txt`, then `python run_local.py` from the project folder.

Step by step, if you prefer:

```bash
pip install -r requirements-dev.txt
export DATABASE_URL=...           # Supabase or any Postgres; optional for the API
python -m db.load && python -m api.training
uvicorn api.main:app --reload     # run from the project root; http://localhost:8000/docs
streamlit run ui/app.py
pytest -v
```

Deployment steps for all three clouds are in [docs/DEPLOY.md](docs/DEPLOY.md).

## Tests

| File | Covers |
|---|---|
| `tests/test_schema.py` | input length (256 accepted, 257 rejected, character cap, empty input), strict dtypes, batch limits |
| `tests/test_attention.py` | returned matrix is (n+1)×(n+1) with rows summing to 1; hand-written attention equals the formula and PyTorch's kernel; masking; padding invariance |
| `tests/test_regression.py` | frozen reference inputs reproduce label, probability and attention to 1e-4 |
| `tests/test_supabase_roundtrip.py` | `/predict` writes a `predictions` row that joins to its `runs` row, with attention JSON and no raw text; `/train` reads `sequences` and writes both `runs` rows |
| `tests/test_shared.py` | tokenizer, vocabulary, padding and masks, packed-LSTM padding invariance, privacy hash |
| `tests/test_healthz.py` | `/healthz`, `/version`, `/classes`, `/runs`, `/predictions` |
| `tests/test_training.py` | shared config for both models, identical batch order, metric maths, both models learn a toy task |
| `tests/test_app.py` | the Streamlit app renders all six tabs when the API is asleep |

52 tests pass locally; GitHub Actions runs the same suite against a Postgres 16 service on every push.

## Engineering Report

### 1. Engineering analysis

Both models were trained on the same 22,500 Supabase rows with the same seed, batches, optimizer and six-epoch
budget, and both peaked at 88.6% validation accuracy. On the 25,000-review test set they finish close: the LSTM at
86.6% accuracy and the attention model at 86.1%, with almost identical F1 (0.863). The gap is small but real: McNemar's test on the
2,700 reviews where exactly one model errs gives p ≈ 0.015, and each accuracy has a 95% interval of about ±0.4
points. The bigger differences are in where and how each model fails.

**Training speed: attention wins, because it is parallel.** An attention epoch took 47 s against 99 s for the LSTM,
2.1 times faster on the same CPU. The LSTM computes h_t from h_(t-1), so a 256-word review needs 256 dependent steps
(twice, since it is bidirectional). Self-attention computes every pair of positions in one matrix product, QK^T, so the
work is wide rather than long. At inference on a fixed 64 × 256 batch the gap is smaller (20 ms vs. 25 ms), because the
attention cost grows with n², which at n = 257 offsets some of the parallel gain.

**Long reviews: attention is slightly better, because every word is one step from every other.** On reviews over
200 words the attention model scores 83.7% against 83.2%. In the LSTM, information from the start of a long review
must survive hundreds of gated updates to reach the final state; in self-attention the path between any two words has
length one, and the `<cls>` token reads all of them directly.

**Short and medium reviews and calibration: the LSTM is better, because it composes in order.** On reviews up to 200
words the LSTM leads (88.8% vs. 87.4% for 101-200 words). It is also better calibrated (expected calibration error
0.071 vs. 0.092) and is confidently wrong (p ≥ 0.9) on 6.3% of reviews against 7.9%. With one layer and one head, the
attention model's decision vector is a weighted average of word vectors; word order enters only through the added
positional encoding, and there is no second layer to combine *not* with *good* or *but* with what follows. The model
behaves like a weighted bag of salient words: a few strongly polar words produce large logits and confident answers
even when context reverses them. The Failure Gallery shows this: *"more suspenseful, more subtle, much, much more
disturbing"* is labelled positive at 99.99% because *subtle* and *suspenseful* take half the weight, and the third
illustrative example, a contrast sentence ending in praise, is called negative at 99.9% because *miscast* dominates.

The models also err on different reviews (1,414 errors only the attention model makes, 1,286 only the LSTM makes),
which suggests an ensemble or a second attention layer as the next experiment. One caveat: validation accuracy was still
creeping up for both models at epoch six, so a larger budget could change the margins.

### 2. Risk and ethics reflection

The people harmed by a confidently wrong score are the students whose comments are misread and the staff judged on
aggregates. A sarcastic or contrast-heavy complaint ("great, another event with no ramp") scored as positive at 99%
drops out of the follow-up queue, and the students most at risk of being misread are the ones who write in dialect or
non-native English. IMDB-trained models carry well-known biases: they learned from movie reviews by a population that
skews English-speaking, Western and male; neutral reviews were removed, so the model cannot say "neutral"; genre words
(*horror*, *funny*) carry borrowed sentiment; identity terms and African-American English are known to shift scores in
sentiment models; and text past 256 words is cut off.

A deployment must disclose: that the model was trained on movie reviews, its test accuracy and calibration, that it
has no neutral class, and that attention weights show what was read rather than proof of why. Seq-Sight's guardrails
are a 65% confidence floor below which the answer is labelled "uncertain, needs a human read"; the model card's
out-of-scope list (no decisions about individuals); a 256-word input limit; and the audit trail linking every score
to the run that produced it. On persistence, the product stores only a keyed hash, the label, the confidence and the
attention weights, never the raw text by default, because survey comments can identify a student even without a
name. The words are stored only when the user opts in.

### 3. Worldview reflection

"Do not boast about tomorrow, for you do not know what a day may bring" (Proverbs 27:1, ESV). A sentiment score
is a smaller claim than a forecast, but it is still a claim about a person's meaning made by a system that cannot know
it. Stewardship of that uncertainty means showing it honestly. Seq-Sight shows the probability, flags anything under
65%, publishes its test accuracy and calibration error, and displays the words it relied on so a reviewer can check
them. It hides more than it shows: the probability is the model's confidence, not the chance it is right, and the
model is overconfident; it cannot tell when a comment lies outside its movie-review experience; it cannot represent
neutrality; and the attention map looks like an explanation even where it is not a causal one. Naming those limits
in the interface and the model card is how the product avoids boasting about what it knows.

### 4. Tests and 5. Deployment

The pytest suite and CI are described in [Tests](#tests); deployment links are in [Deliverables](#deliverables).

## Individual contribution

I completed this project, so every task below is my contribution.

* Chose variant B and wrote the pitch, customer data story and user stories.
* Wrote the SQL migration (`sequences`, `runs`, `predictions`, row-level security, comparison view) and `db/load.py`.
* Built the shared tokenizer, vocabulary, padding/masking and privacy-hash module, with unit tests.
* Built the packed-sequence BiLSTM baseline and the hand-written scaled dot-product self-attention model.
* Trained both models under matched conditions from Supabase rows and persisted both runs; generated the comparison table by SQL.
* Built the FastAPI service (6 endpoints, validation layer, prediction logging) and deployed it to Render.
* Built the six-tab Streamlit app (derivation with worked example, Try It heatmaps, comparison, audit drilldown, failure gallery, model card) and deployed it to Streamlit Cloud.
* Wrote the pytest suite, GitHub Actions CI, model card, dataset card, privacy statement and this report.
* Recorded the product presentation: TODO video link.

**All project tasks:** product brief and variant choice · customer story · SQL migration · corpus load · LSTM baseline ·
self-attention model · matched training and evaluation · runs persisted to Supabase · FastAPI backend · Streamlit
frontend (six tabs) · pytest tests · CI · deployment to three clouds · README, model and dataset cards · engineering
report · video presentation.

## References

* Maas, A. L., et al. (2011). Learning word vectors for sentiment analysis. *ACL*.
* Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
* Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*.
* Jain, S., & Wallace, B. C. (2019). Attention is not explanation. *NAACL*.
* Sap, M., et al. (2019). The risk of racial bias in hate speech detection. *ACL*.
