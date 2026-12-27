# IMDb movie review sentiment analysis

Educational binary sentiment classification comparing Naive Bayes, Linear SVM,
a feed-forward neural network, and a pretrained DistilBERT checkpoint. This
corrected source-only release replaces unverified historical results and charts with a
specified experiment and reproducible synthetic pipeline tests. **Full real-data
training/evaluation has not been rerun; no new accuracy or timing claim is made.**

## Quick verification (small, synthetic, no model download)

Use Python 3.12 in a virtual environment:

```sh
python -m pip install -r requirements-smoke.txt
python -m unittest discover -s tests -v
```

The tests cover deterministic stratified split/row identity, subset isolation,
validation-only token exclusion from the vocabulary, negation-cue preservation
(including `without`, `nothing`, and `nobody`), ordinary non-markup angle
brackets, strict transformer output labels, known
metric values, and notebook structure/compilation. Synthetic tests are not
evidence of IMDb model performance. Preserving individual negation cues does not
prove that unigram TF-IDF captures negation scope or word order.

## Full experiment (not run as part of this release)

In a fresh Python 3.12 environment, install `requirements.txt`, launch Jupyter
and execute `PROJECT_NLP.ipynb` sequentially. This requires network access to the
pinned dataset and pretrained checkpoint, substantial RAM for dense float32
TF-IDF matrices (about 450 MB for the largest training matrix alone), and
potentially GPU acceleration. The full dependency stack has lower bounds only;
lock and independently verify the resolved environment before making a
reproducibility claim.

1. Split the official IMDb training partition 90/10, stratified by label, before
   TF-IDF fitting. Record class counts and original row indices. Official split
   prefixes distinguish identities, not duplicate text. Normalized-content overlap has not been measured.
   Before a fresh benchmark, define how duplicate or conflicting rows will be
   treated, audit cross-split content fingerprints and preserve training-only
   vocabulary fitting.
2. Fit each training-only subset (1,000 / 10,000 / full training partition) and
   compare classical learning curves on validation data. No test tuning.
3. Fit the full-training feed-forward network with explicit transformed
   validation data for early stopping; retain the fixed pretrained transformer.
4. Evaluate the four predeclared configurations on the official held-out split
   after training decisions are complete. Derive accuracy and positive-class
   precision/recall/F1 and comparison plots from the same generated metrics
   table; no asserted winner or hardcoded execution times.
5. Demonstrate invented reviews and model-assigned scores, not calibrated
   confidence. Report aggregate error counts instead of raw review excerpts.

Because earlier project versions already used the official test partition,
the new run would still be a fixed historical benchmark, not an untouched
independent research holdout. A genuinely fresh holdout is needed before
claiming unbiased performance following test-informed development.

## Inputs and provenance

- [Stanford Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb),
  official Hugging Face dataset at revision
  `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` (metadata verified 24 Dec 2026).
- [DistilBERT SST-2 checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english),
  revision `714eb0fa89d2f80546fda750413ed43d93601a13` (metadata verified same date).
  Evaluated without IMDb fine-tuning; truncates inputs to 512 tokens.
- Dataset card metadata labels its license as "other"; checkpoint metadata
  specifies Apache-2.0. No dataset records or pretrained weights are bundled.
  Verify applicable data and model terms before redistributing artifacts.

The project intentionally does not distribute saved row-level review outputs,
screenshot results, or the older metrics. Older results belonged to the
previous evaluation design and cannot validate the corrected experiment.
Seeds control selected sources of randomness, not every hardware/backend
operation. A full reviewed rerun with exact dependency versions, split
assertions, generated metrics and hardware metadata is a release gate for
performance claims. No production service or general sentiment reliability
claim is made.

The tokenizer supports common ASCII and right-curly apostrophe negations;
other Unicode spellings and general word-order understanding are not supported.
Keep downloaded data, trained weights and generated artifacts out of Git; ignore
rules are a staging safeguard, not a rights/privacy review.

## Repository provenance

Original educational project by Braille Nshuti Rusingiza. This is a new,
source-only repository prepared from the reviewed project implementation;
historical records and materials are retained privately. The privacy and
correctness maintenance was AI-assisted. Original project and third-party
credit remain intact. No historical results or commit-history continuity are
claimed for this replacement.
