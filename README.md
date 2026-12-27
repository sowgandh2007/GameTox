# GameTox

**[Open the chat scanner](https://gametox.streamlit.app/)** · [How it works](GameTox_Portfolio/docs/SPELLING.md) · [Results](GameTox_Portfolio/results/spelling.csv)

GameTox uses character TF-IDF and classical machine learning to flag potentially toxic gaming chat for human review. Try `12fc3k`, `n@@b` and `gg 3v3` in the mobile dashboard. Switch models to rescan the same message.

## What makes disguised chat hard?

None of the 1,448 training messages contained digits. A fixed substitution like `3 → e` helps with `h3llo` but fails when a player inserts digits as noise. GameTox now searches for whole-word spellings, then asks the selected classifier to read the recovered message. The dashboard shows what it read. There is no hardcoded verdict for `12fc3k`.

The three available options are **Dual normalization** (default Extra Trees), **Balanced** (class-weighted Extra Trees) and **Lightweight** (logistic regression). All use the same recovery code. The original fitted models and their three-class outputs remain available for comparison.

## Evaluation

![Toxic recall on original and simulated chat before and after spelling recovery](GameTox_Portfolio/assets/spelling.png)

The table compares binary decisions from the **same Dual normalization model** before and after adding spelling recovery. Classes 1 and 2 count as toxic. Each pair uses the same messages. The edited sets overlap and should not be added together.

| External development condition | Messages | Toxic recall | False alarms | Binary macro F1 |
|---|---:|---:|---:|---:|
| Original messages | 2,965 | 85.2% → 85.3% | 43 → 43 | .917 → .917 |
| Repeated vowel | 2,936 | 81.2% → 83.5% | 44 → 45 | .897 → .908 |
| Added dots | 2,836 | 75.7% → 81.4% | 34 → 37 | .871 → .898 |
| Digit substitutions | 2,938 | 62.8% → 78.4% | 25 → 31 | .811 → .888 |
| Inserted digits + missing vowel | 2,836 | 16.5% → 67.6% | 10 → 27 | .506 → .832 |

In the mixed simulation, the scanner caught **892 of 1,319** toxic messages, up from 217. It still missed 427 and incorrectly flagged 27 of 1,517 non-toxic messages. On unmodified external data the change amounted to one additional correct prediction.

**Limits.** These are development measurements. We reviewed these data during iteration and designed the mixed simulation around a known failure. Simulations inherit the original labels. They cannot establish how often real players evade detection. The models can misread jokes, names, quotes and ordinary game terms. A narrow legacy rule for `n@@b` is identified separately when it overrides a prediction. Use the output for review only.

The [original three-class experiments](GameTox_Portfolio/README.md) measure a harder task. The default model's **79.01% three-class validation accuracy** and **90.06% binary validation accuracy** reflect different scoring rules on the same 362 messages.

## Run locally

From the repository root with Python 3.12, create and activate a virtual environment, then run

```sh
python -m pip install -r GameTox_Portfolio/requirements.txt
python -m streamlit run GameTox_Portfolio/app.py
```

The fitted models are included. To run the public tests in a second terminal with the same environment activated

```sh
cd GameTox_Portfolio
python -m unittest discover -s tests -v
```

No chat files are required for the scanner or public tests. The split audit skips automatically without authorized local datasets. See [data and provenance](GameTox_Portfolio/docs/DATA_AND_PROVENANCE.md) and [experiment instructions](GameTox_Portfolio/docs/SPELLING.md).

## Project notes

This AI-assisted student project started with Bag of Words, TF-IDF, word and character n-grams and a Naive Bayes baseline. It explores overfitting, class imbalance, precision, recall and macro F1. [Original learning plan](GameTox_Portfolio/docs/original-learning-plan.md)
