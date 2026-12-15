"""Binary toxicity model, trained on repository data and cached by the UI."""
from pathlib import Path
import re
import unicodedata
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.ensemble import ExtraTreesClassifier
from src.features import normalize

ROOT = Path(__file__).resolve().parents[1]

def canonical(text):
    text = unicodedata.normalize("NFKC", str(text).lower().strip())
    # Resolve ambiguous @ only inside this known gaming term.
    text = re.sub(r"(?<!\w)n[.\-_* ]*[o0@][o0@.\-_* ]*b(?!\w)", "noob", text)
    return normalize(text)

def train_binary(feedback=False):
    df = pd.read_csv(ROOT / "data/processed/expanded_split/train.txt", keep_default_na=False)
    df["message"] = df.message.astype(str).str.lower().str.strip()
    df = df[df.target.isin([0,1,2]) & df.message.ne("")]
    conflicts = df.groupby("message").target.nunique()
    df = df[~df.message.isin(conflicts[conflicts > 1].index)].drop_duplicates("message")
    weights = np.ones(len(df))
    if feedback:
        extra = pd.read_csv(ROOT / "data/processed/feedback_binary.csv", keep_default_na=False)
        extra = extra[~extra.message.isin(df.message)].drop_duplicates("message")
        weights = np.r_[weights, np.full(len(extra), 3.)]
        df = pd.concat([df, extra], ignore_index=True)
    opts = dict(analyzer="char_wb", ngram_range=(2,5), max_features=3000,
                min_df=2, max_df=.95, sublinear_tf=True)
    model = Pipeline([
        ("features", FeatureUnion([
            ("raw", TfidfVectorizer(**opts)),
            ("normalized", TfidfVectorizer(**opts, preprocessor=canonical))])),
        ("selector", SelectPercentile(chi2, percentile=50)),
        ("model", ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                      n_jobs=2, random_state=42))])
    return model.fit(df.message, df.target.ne(0).astype(int), model__sample_weight=weights)
