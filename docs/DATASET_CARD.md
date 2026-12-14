# Dataset card: IMDB Large Movie Review Dataset (as stored in Seq-Sight)

| | |
|---|---|
| Source | Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). *Learning word vectors for sentiment analysis.* ACL. |
| Copy used | Keras-hosted copy: `storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz` + `imdb_word_index.json` (downloaded by `db/load.py`) |
| Size | 50,000 reviews, 25,000 positive / 25,000 negative |
| Stored in | Supabase table `public.sequences (review_text, label, split, source_idx)` |
| Splits | `train` 22,500 and `val` 2,500 (seeded shuffle, seed 42, of the official 25,000 training reviews); `test` 25,000 (official test half) |
| Labels | 1 = positive (rating ≥ 7/10), 0 = negative (rating ≤ 4/10); neutral reviews (5-6) were excluded by the dataset authors |
| Licence / terms | Released for research use by the Stanford AI Lab; reviews are public IMDb user posts |

## Text representation

The Keras copy stores each review as word indices. `db/load.py` maps them back to words, so `review_text` is
**lowercased, with punctuation removed**; the word sequence is otherwise the original review. Leftover HTML line
breaks appear as the token `br` and are dropped by the tokenizer.

## Tokenization (`shared/tokenizer.py`, unit-tested in `tests/test_shared.py`)

1. lowercase; replace `<br />` with a space
2. tokens = runs of `[a-z0-9']`; surrounding apostrophes are stripped; `br` is dropped
3. vocabulary = the 20,000 most frequent training-split tokens with frequency ≥ 2, plus `<pad>`=0, `<unk>`=1, `<cls>`=2
4. truncate to the first 256 tokens (median review: 174 tokens; about 25% of reviews are longer and lose their ending)
5. batches are right-padded with `<pad>`; a boolean mask marks real tokens
   * LSTM: `pack_padded_sequence(..., lengths)` so the recurrence stops at each review's true length
   * attention: `<cls>` is prepended and padded keys get a score of −∞ before the softmax

The same function runs in training and in the API, so a user's free text is represented exactly as training text was.

## Known limitations and biases

* **Domain shift.** Movie reviews, not student surveys. Words like *horror*, *funny*, *boring plot* carry
  genre-specific meaning; short, polite survey answers ("it was fine") are out of distribution.
* **Polarised by construction.** Neutral reviews were removed, so the model has never seen a neutral label and will
  force mixed answers into positive or negative. Seq-Sight flags confidence under 65% as "uncertain" for this reason.
* **Demographic and dialect bias.** IMDb reviewers skew English-speaking, male and Western. Sentiment models trained
  on such data are known to score African-American English, non-native English and identity terms
  (e.g. *gay*, *Muslim*, *Black*) differently from equivalent sentences without them.
* **Length.** Truncation at 256 tokens drops the end of long reviews, where reviewers often state their verdict.
* **Ratings, not feelings.** Labels come from star ratings, which only loosely track the sentiment of every sentence.
