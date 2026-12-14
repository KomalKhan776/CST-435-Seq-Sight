# Seq-Sight explained (study guide for your video and questions)

## 1. The problem in one paragraph

A campus operations team has hundreds of free-text survey comments after every event. They want a tool that says
whether each comment is positive or negative, **shows which words drove that answer**, and **keeps a record of every
prediction** so the weekly review can check what the tool said. Seq-Sight is that tool. We cannot train on real
student surveys (there are no labels and they are private), so the model learns from 50,000 labelled IMDB movie
reviews, which is the standard public dataset for this task. That mismatch is itself a risk the report discusses.

## 2. What happens when someone clicks "Predict"

1. **Streamlit (Streamlit Cloud)** sends the text to the API: `POST /predict {"text": "..."}`.
2. **FastAPI (Render)** checks the input (it must be a string, at most 256 words; otherwise HTTP 422).
3. The **tokenizer** lowercases the text, splits it into words and turns each word into a number from a
   20,000-word vocabulary. Unknown words become `<unk>`.
4. The **attention model** reads the numbers and returns: a label, a probability, and an attention matrix.
5. The API **logs** a row in Supabase `predictions`: a keyed hash of the text (not the text), the label, confidence,
   the attention numbers, and which training run produced the model.
6. Streamlit draws the **heatmap** and the **Recent Predictions** tab reads Supabase directly with the public anon key,
   which is only allowed to read.

Three clouds, three jobs: Streamlit shows, FastAPI thinks, Supabase remembers.

## 3. The data and how text becomes numbers

* `db/load.py` puts the 50,000 reviews into the Supabase table `sequences (review_text, label, split)`:
  22,500 train, 2,500 validation (for choosing the best epoch), 25,000 test (touched once, for the final score).
* Reviews have different lengths, but a batch of tensors needs one length. So shorter reviews are **padded** with
  `<pad>` (id 0) and a **mask** records which positions are real. This is the "sequence representation" part.
* The vocabulary is built from the training split only, so the test set never leaks into training.

## 4. The two models, in plain words

**LSTM baseline (the "reader").** It reads one word at a time, left to right (and a second copy right to left),
keeping a memory vector `h_t` that it updates after each word: `h_t = f(h_{t-1}, word_t)`. Gates decide what to
forget and what to keep. The last memory vector is the summary used to decide positive or negative.
*Packed sequences* tell PyTorch each review's true length so the LSTM stops at the last real word and never reads
padding.

**Self-attention model (the "scanner").** It looks at all words at once. Every word asks a question (query `q`),
offers a label (key `k`) and carries content (value `v`). How much word *i* listens to word *j* is
`softmax(q_i · k_j / √d_k)`, and word *i*'s new vector is the weighted average of the values. A special `<cls>`
token is put in front; its row of the attention matrix is a set of weights over all the words, and the classifier
reads only `<cls>`'s output. **That row is the explanation**: it shows exactly how much each word's vector was
mixed into the decision. Positional encodings (sine/cosine waves) are added so the model knows word order, since
attention by itself does not. The block is written by hand (`models/attention.py`), not imported.

## 5. Why divide by √d_k (you will be asked this)

If the parts of `q` and `k` are random with variance 1, the dot product of two d_k-long vectors has variance d_k.
Our d_k is 128, so raw scores would have standard deviation of about 11. A softmax over numbers that far apart puts
almost all the weight on one word (it "saturates"), and its gradient becomes almost zero, so the model stops learning
where to look. Dividing by √d_k brings the variance back to 1. The Concepts tab shows this with a worked example and a
chart.

## 6. A fair comparison

Both models used the same rows, tokenizer, vocabulary, 256-word cut-off, random seed, batch order, optimizer (AdamW,
learning rate 0.002), loss (cross-entropy), 6-epoch cap and early-stopping rule (`api/configs/default.yaml`), and
almost the same number of parameters (2.73M vs 2.69M). Both runs are saved in Supabase `runs`, and the README table is
generated from them by SQL.

## 7. What the results mean

| | LSTM | Attention | Why (the architecture link) |
|---|---|---|---|
| Test accuracy | 86.6% | 86.1% | close; McNemar p ≈ 0.015 says the small gap is real |
| Time per epoch | 99 s | 47 s | attention handles all words in parallel; the LSTM must go step by step |
| Reviews > 200 words | 83.2% | 83.7% | in attention every word is one step from every other; the LSTM must carry early words through hundreds of updates |
| Calibration error | 0.071 | 0.092 | one attention layer acts like a "weighted bag of strong words": a few polar words give very confident answers even when *not* or *but* flips the meaning |

The Failure Gallery shows that last point: *"more suspenseful, more subtle, much more disturbing"* (a negative
review) is called positive at 99.99% because *subtle* and *suspenseful* take half the weight. A good live demo: type
*"The food was not bad at all and the staff were not unfriendly"*. The attention model says negative with near 100%
confidence.

## 8. Explainability, honestly

The heatmap shows **what the model read**, not proof of **why**. A word with high weight fed the decision, but removing
it might not flip the answer (Jain & Wallace, 2019, "Attention is not explanation"). That is why the app calls it a
lead to check, not a verdict.

## 9. Privacy and the audit trail

* Stored: a keyed hash (HMAC-SHA256) of the text, label, confidence, an "uncertain" flag, attention numbers, token
  count, latency, and the run id.
* Not stored: the raw text (unless the user ticks the opt-in box), IP address, or any identity.
* Why keyed: a plain hash of "great event" could be reversed by hashing common phrases; the secret key held only by the
  API stops that.
* The anon key used by Streamlit can only read `runs` and `predictions` (row-level security). It cannot write and cannot
  read the corpus.

## 10. Guardrails (ethics)

* Under 65% confidence the app says "uncertain: needs a human read" (the fallback).
* Accuracy is shown with a 95% interval, and calibration error is shown next to it.
* The model card discloses: trained on movie reviews, no neutral class, known dialect and identity-term bias, and
  "never use this for decisions about an individual".

## 11. Training inside FastAPI

`POST /train` (with a secret header) makes the Render API pull a subset of rows from Supabase, train both models with
the shared config, and write two new rows to `runs`. The served models come from the full 50,000-review training run
on a laptop, because Render's free instance has only 512 MB of memory.

## 12. Tests (52)

Input-length and type validation · the attention matrix has shape (n+1)×(n+1) and rows sum to 1 · the hand-written
attention equals the formula and PyTorch's own kernel · padding never changes an answer · a frozen reference input
gives the same probability to 4 decimals · `/predict` writes a Supabase row joined to its `runs` row with no raw text ·
`/train` reads `sequences` and writes runs · the app still renders when the API is asleep.

## 13. Questions your instructor might ask

* **Why IMDB and not Jena?** Word heatmaps are easy for non-experts to read; text gives the packing/masking and
  privacy work the course stresses.
* **Why `<cls>` and not average pooling?** With `<cls>`, one row of the attention matrix is exactly the weighting fed to
  the classifier, so the explanation is tied to the decision.
* **Why is attention faster to train but barely faster at inference?** Training wins from parallelism; at inference the
  n² attention cost (257 × 257 pairs) eats part of the gain on a CPU.
* **What would you do next?** Calibrate with temperature scaling, add a second attention layer or more heads to handle
  negation, and test on real (consented) survey comments.
