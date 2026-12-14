# Model card: Seq-Sight sentiment models

**Owner:** Saadat (sole author) · **Version:** 1.0.0 · **Variant:** B, binary sentiment on IMDB · **Serving:** FastAPI on Render.com

## Models

| | LSTM baseline | Self-attention (served by default) |
|---|---|---|
| Architecture | 20k × 128 embedding → bidirectional LSTM (96 units per direction) over a `PackedSequence` → linear | 20k × 128 embedding × √128 + sinusoidal positions → **one hand-written single-head self-attention block** (pre-LayerNorm, residual, GELU feed-forward 256) → `<cls>` vector → linear |
| Parameters | 2,733,954 | 2,692,994 |
| Explanation | none (score only) | full (n+1)×(n+1) attention matrix; row 0 (`<cls>`) shown as the word heatmap |

**Training (identical for both):** rows read from Supabase `sequences`; 22,500 train / 2,500 val / 25,000 test;
tokenizer and 20,000-word vocabulary from `shared/tokenizer.py`; first 256 tokens; batch 64 with length bucketing in the
same seeded order; AdamW (lr 2e-3, weight decay 0.01), gradient clipping 1.0, cross-entropy loss, dropout 0.3;
at most 6 epochs, best validation accuracy kept (patience 2); seed 13; CPU only.

## Test-set results (25,000 reviews)

| Metric | LSTM | Attention |
|---|---|---|
| Accuracy (95% Wilson CI) | 86.58% (86.16-87.00) | 86.07% (85.64-86.50) |
| F1 (positive class) | 0.8633 | 0.8631 |
| Precision / recall | 0.880 / 0.847 | 0.849 / 0.878 |
| Expected calibration error | 0.071 | 0.092 |
| Wrong with ≥ 90% confidence | 6.3% of reviews | 7.9% of reviews |
| Accuracy, reviews > 200 words | 83.2% | 83.7% |
| Seconds per epoch (4 CPU cores) | 98.9 | 46.6 |

The live numbers come from the `runs` table (Baseline vs. Attention tab). A retrain will change them slightly.

## Intended use

* Scoring short free-text answers in student and event surveys **in aggregate**, as one input to a weekly review.
* Pointing reviewers to the words that drove a score so they can read the original answer themselves.

## Out of scope

* Any decision about an individual student or staff member (grades, discipline, performance review).
* Non-English text, very short answers ("ok", "fine"), and texts over 256 words (rejected by the API).
* Treating the score as "how satisfied" someone is: the model only learned positive vs. negative movie reviews.

## Known limitations

* **Domain shift.** Trained on movie reviews. Genre words (*horror*, *funny*, *scary*) and plot summaries carry
  sentiment in this data that they do not carry in a survey.
* **No neutral class.** Neutral reviews were removed from IMDB, so mixed or neutral answers are forced into a side.
  Answers under 65% confidence are flagged **uncertain** and should go to a person.
* **Negation, contrast and sarcasm.** One attention layer weighs words mostly independently; *not good*, *bad but
  brilliant* and *"a real hoot, unintentionally"* are frequent confident errors (see the Failure Gallery).
* **Overconfidence.** Neither model is temperature-calibrated; the attention model is the worse of the two (ECE 0.092).
* **Bias.** Sentiment models trained on review data score dialects (e.g. African-American English), non-native
  phrasing and identity terms differently from equivalent standard text. This was not audited on survey data.
* **Attention is not proof.** The heatmap shows which value vectors were averaged into the decision, not a causal
  account of why; a high-weight word may not change the outcome if removed.

## Data handling

Raw input text is never stored. Each prediction stores a keyed HMAC-SHA256 hash of the normalised text, the label,
confidence, the uncertainty flag, the attention weights, the token count, latency and the serving run id. The words
themselves are stored only when the user ticks the opt-in box. See *Data persisted / not persisted* in the README.
