# How GameTox reads disguised chat

## A worked example

For `12fc3k`, a simple character replacement map tries to read the 3 as an e. The spelling search considers a second possibility. A digit can be noise.

1. The search keeps prefixes of reviewed spellings. At each digit it can either follow a plausible letter or ignore the digit at a cost of one.
2. Ignoring 1, 2 and 3 leaves `fck`, a listed abbreviation for `fuck`. The search prefers the least costly whole-word reading and leaves tied interpretations alone.
3. The app sends the original and recovered messages through the **same** fitted model in one batch. It uses the recovered prediction for the scan. An always-clean test model still returns non-toxic for this example.
4. The default model predicted class 0 for the original spelling and class 2 for the recovered spelling. Both class 1 and class 2 count as toxic. A separate legacy n@@b rule can still override a clean prediction. The scanner reports a rule override explicitly.

This is a deterministic spelling algorithm followed by ML classification. No weights were retrained. The model still sees the surrounding message, so predictions can change with context.

## What the code does

- [Spelling search](../src/spelling.py) uses dynamic programming. It remembers the cheapest way to reach each prefix. The vocabulary is manually reviewed. A token can contain up to four ignored digits and must have at least two letters. It skips tokens longer than 64 characters. It handles some repeated letters, spaced letters, punctuation, invisible characters and lookalikes.
- The search permits one missing vowel in selected words when at least two digits have been discarded. For example, dropping the vowel in both *cant* and *cunt* yields the same short form, so that form is excluded. The scanner also avoids rewriting `sh0t`. A model can still flag an unchanged word on its own.
- [Inference](../src/predict.py) preserves the raw `class`, `score` and `p0`–`p2`. The `model_input` and `scan_class` fields describe the second reading. The final binary decision is `toxic`. Its `decision_source` is `model`, `recovered` or `rule`. Model scores are uncalibrated.
- [Dashboard](../app.py) keeps the most recent scan in the current session. It caches model objects, and does not write player messages to disk. Streamlit sends input to the app server. Avoid pasting private conversations.

## Reproducing the benchmark

The [CSV](../results/spelling.csv) contains aggregate binary results for three models, three development splits and five input conditions. The original scanner used the largest of three class scores, grouping predicted classes 1 and 2, plus the legacy n@@b check. The new scanner keeps that grouping. Both versions use identical fitted pipelines. The new spelling search runs before the vectorizer, so it does not change the normalization function stored in the serialized pipelines.

The three existing transformations double the first vowel, insert dots into the first word of at least four letters, or replace a/e/i/o/s with 4/3/1/0/5. The mixed transformation takes every ASCII word of at least four letters, removes its first vowel if present, adds 12 in front and inserts 3 before the last character. Only changed messages are included for each simulation. The mixed benchmark reflects the motivating example and is especially favorable to the decoder. The results informed development. Real evasions and fresh, independently annotated chat remain untested.

From `GameTox_Portfolio` with the app dependencies installed

```sh
# Tests use public, hand-written examples. The private split audit is conditional.
python -m unittest discover -s tests -v

# Redraw the figure using only the public results.
python -m pip install matplotlib
python -m experiments.plot_spelling

# Requires the authorized local data described below.
python -m experiments.spelling
```

The last command uses the existing [split loader](../src/train.py). It needs `data/processed/expanded_split/{train,validation}.txt` and `data/raw/{train,validation,test,larger_test}.txt` with message and target columns. It never refits the models or exports per-message predictions. The 2,965 external development messages exclude exact known overlap after lowercasing and trimming. This does not rule out near-duplicates. See [provenance](DATA_AND_PROVENANCE.md).
