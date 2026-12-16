# GameTox

An AI-assisted student machine learning project exploring gaming chat toxicity detection with classical NLP and ML.

**Live demo:** [gametox.streamlit.app](https://gametox.streamlit.app/)

The mobile-friendly retro dashboard offers Balanced Extra Trees, lightweight Logistic Regression and Dual Normalization Extra Trees. It combines ML predictions with a narrow rule for known obfuscated insults; rule-based flags are identified separately. Outputs are experimental and intended for human review, not automatic bans.

## Learning outcomes

- Bag of Words, TF-IDF and word/character n-grams.
- Text preprocessing and normalization.
- Naive Bayes as a text classification baseline.
- Overfitting, class imbalance, precision, recall and macro F1.
- Practical familiarity with scikit-learn.

The final three-class pipeline improved over the initial baseline, but severe-toxicity detection and generalization remain limitations. Evaluation datasets were used during development; results are not independent final-test estimates.

## Run locally

From the repository root, using Python 3.12 on Windows:

```powershell
cd GameTox_Portfolio
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

See [project documentation](GameTox_Portfolio/README.md) for experiments, methodology, results and limitations, and the [original learning plan](GameTox_Portfolio/docs/original-learning-plan.md) for the initial study roadmap.

## Data and responsible use

This public release does not distribute the training or evaluation messages, feedback records, or message-level error exports. The demo uses fitted models and does not need those datasets. See [data and provenance](GameTox_Portfolio/docs/DATA_AND_PROVENANCE.md) for the source and limitations. This is a learning prototype, not a production moderation service.
