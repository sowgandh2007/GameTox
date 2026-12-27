# GameTox — Robust gaming chat classification

**[Try the scanner](https://gametox.streamlit.app/) · [Binary evaluation and spelling recovery](../README.md#evaluation)**

A retro arcade dashboard compares lightweight classical ML pipelines for Dota 2 chat and tests resistance to simulated spelling obfuscation.

## Run on Windows (Python 3.12 recommended)

Open the repository root in PowerShell and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r GameTox_Portfolio/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run GameTox_Portfolio/app.py
```

For the remaining commands, change into GameTox_Portfolio. No retraining is required. Five fitted pipelines are bundled, serialized with scikit-learn 1.8.0. Only load trusted local model files. The demo uses fitted models and does not need chat datasets. Reproducing training with `python -m src.train` requires separately obtained data you are authorized to use. The public notebooks have saved outputs cleared. Run `python -m unittest discover -s tests -v` for tests. Open `presentation.html` directly in a browser for an offline summary (no Python required).

## Original three-class experiments

| Model | Validation accuracy | Validation macro F1 | External development accuracy | External macro F1 |
|---|---:|---:|---:|---:|
| Baseline Extra Trees | 77.90% | .7093 | 78.38% | .7007 |
| Balanced Extra Trees | 77.35% | .7143 | 77.57% | .6927 |
| Augmented Extra Trees | 77.35% | .7099 | 77.47% | .6927 |
| Dual normalization Extra Trees | **79.01%** | **.7239** | **78.55%** | **.7027** |
| Logistic Regression | 74.59% | .6853 | 77.47% | .6970 |

Dual normalization was highest in this run's 3-fold CV macro F1 (.7348) and is the dashboard default. Raw and normalized TF-IDF are concatenated, then chi-square retains 50% of features. It improves simulated external leetspeak F1 from .4721 to .6108 and punctuation F1 from .6056 to .6712. External class-2 recall remains 46.94% (baseline 47.16%); logistic regression is faster and has 50.44% class-2 recall. No significance test or fresh independent validation supports claims of superiority. Train/validation gap for dual normalization is 17.20 percentage points. Different sklearn versions/augmentation filtering can change old results slightly. Do not compare old CV and new CV as if folds/configurations were identical.

## Organization

- `src/`: normalization, reproducible training/evaluation, shared inference API.
- `app.py`: mobile message scanner with three model choices, spelling recovery and model details.
- `experiments/augmentation.py`: retained original synthetic and augmentation experiment; run `python -m experiments.augmentation --root . --out results/augmentation_rerun`.
- `experiments/benchmark.py`: reconstructed optional 13-algorithm/3-representation benchmark (not executed in this cleanup; historical exact tuning notebook missing).
- `models/`: five newly fitted pipelines, with preprocessing bundled.
- `results/`: new audited metrics, confusion matrices and timings; `historical/` contains earlier uploaded results.
- `notebooks/`: original nonempty learning notebooks. Archived notebooks may have old paths and extra dependencies; not needed for the application.
- `docs/`: learning guide, provenance, presentation notes.
- `tests/`: automated tests for the dashboard, spelling recovery, model predictions and blank input, plus a split-isolation check when authorized local data is present.

## Evaluation protocol and limitations

Training 1,448, validation 362, original test development 628, external development 2,965. Exact lowercased/trimmed duplicates and conflicting labels removed within the splits; training has zero exact overlap with each evaluation split. Two normalized-text overlaps with external data remain diagnostic of possible near-duplicates, not necessarily duplicates. Original and external test sets have already been examined, so neither qualifies as a fresh final test. Original match metadata unavailable in these files. The original dataset's precise annotation guidelines and redistribution rights remain unverified. Display names are provisional. Synthetic distortions inherit labels and are not real attacks or human-annotated examples. The synthetic class-2 dataset did not improve earlier cross-validation. Scores are uncalibrated and not grounds for automatic bans. Cross-game generalization, context-aware classification and fresh independently annotated evaluation remain future work.

## Authorship / learning

This is an AI-assisted student project. The uploaded historical experiments are preserved; the cleanup, modular scripts, new normalization experiment, dashboard and documentation were produced with ChatGPT assistance. Review `docs/LEARNING_GUIDE.md` before presenting. Do not claim to have independently implemented or understood code you have not reviewed. The original ZIP remains the backup. Keep the data and message-level outputs private until licensing and privacy requirements are verified.
