# GameTox
Machine learning-based gaming chat toxicity detection using NLP, classical ML and transformers.

## Learning goals
- Data analysis with NumPy, Pandas and Matplotlib.
- NLP with Bag of Words and TF-IDF.
- Compare Naive Bayes, Logistic Regression and linear SVM.
- Evaluate precision, recall, F1 and PR-AUC.
- Optional DistilBERT and Streamlit demo.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Roadmap
See [learning plan](docs/learning-plan.md).

## Data and status
Candidate datasets: GameTox and Jigsaw Toxic Comments. Verify licensing, availability and label compatibility before use. Do not commit raw chat or personal data. No trained models yet; predictions are intended for human review, not automatic bans.
