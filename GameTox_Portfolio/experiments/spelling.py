"""Compare the previous and new binary decisions. Write aggregates only.

Run from GameTox_Portfolio with authorized local evaluation files:
    python -m experiments.spelling
"""
import re

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from experiments.augmentation import distort
from src.predict import ROOT, classify, load_model, moderation_decision
from src.train import load_data


def mixed(text):
    """Attack all words of 4+ letters, independent of the labels and vocabulary."""
    def scramble(match):
        word = match.group()
        # Numeric padding + first vowel deletion + an inserted digit.
        stem = re.sub("[aeiou]", "", word, count=1)
        return "12" + stem[:-1] + "3" + stem[-1]
    return re.sub(r"\b[a-z]{4,}\b", scramble, text)


def variants(series):
    yield "original", series
    for kind in ("leet", "punct", "repeat", "mixed"):
        changed = series.map(mixed if kind == "mixed" else lambda text: distort(text, kind))
        yield kind, changed[changed.ne(series)]


def compare(model, messages, labels):
    rows, _ = classify(model, messages)
    previous = [moderation_decision(t, c)[0] for t, c in zip(messages, rows["class"])]
    for version, decisions in (("previous", previous), ("recovery", rows.toxic)):
        tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[False, True]).ravel()
        yield {
            "version": version, "n": len(labels), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "accuracy": accuracy_score(labels, decisions),
            "precision": precision_score(labels, decisions, zero_division=0),
            "recall": recall_score(labels, decisions, zero_division=0),
            "toxic_f1": f1_score(labels, decisions, zero_division=0),
            "macro_f1": f1_score(labels, decisions, average="macro", zero_division=0),
        }


def main():
    data = load_data()
    records = []
    for name in ("Dual normalization", "Balanced", "Lightweight"):
        model = load_model(name)
        for split in ("validation", "original_test_development", "external_development"):
            df = data[split]
            for kind, messages in variants(df.message):
                labels = df.loc[messages.index, "target"].ne(0)
                for record in compare(model, messages, labels):
                    records.append({"model": name, "split": split, "variant": kind, **record})
        print(name, "complete", flush=True)
    report = pd.DataFrame(records)
    report.to_csv(ROOT / "results" / "spelling.csv", index=False, float_format="%.6f")
    print(report[report.split == "external_development"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
