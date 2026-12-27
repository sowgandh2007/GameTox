"""GameTox inference. Keep base-model scores separate from scan decisions."""
from pathlib import Path
import re
import time
import unicodedata

import joblib
import pandas as pd

from src.spelling import recover_spelling

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    "Standard": "baseline",
    "Lightweight": "lightweight",
    "Robust augmentation": "robust",
    "Dual normalization": "dual_normalized",
    "Balanced": "balanced",
    "Binary Extra Trees": "binary",
    "Binary + feedback": "binary_feedback",
}


def load_model(name):
    artifact = MODES[name]
    if artifact in ("binary", "binary_feedback"):
        from src.binary_model import train_binary
        return train_binary(feedback=artifact == "binary_feedback")
    return joblib.load(ROOT / "models" / f"{artifact}.joblib")


# Preserve the original narrow policy as a last resort, separately attributed.
OBFUSCATED_INSULT = re.compile(r"(?<![\w@])n(?=[o0@]*@)[o0@]{2,}b(?![\w@])")


def moderation_decision(text, predicted_class):
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    if OBFUSCATED_INSULT.search(normalized):
        return True, "rule"
    return int(predicted_class) != 0, "model"


def classify(model, messages):
    """Batch original and changed texts in one call. Raw class/score/p* stay intact."""
    originals = [str(message) for message in messages]
    texts = [message.lower().strip() for message in originals]
    start = time.perf_counter()
    recovered = [recover_spelling(text) for text in texts]
    if not texts or any(not text.strip() for text in recovered):
        raise ValueError("Messages cannot be blank.")

    inputs = texts.copy()
    indices = []
    for i, (text, candidate) in enumerate(zip(texts, recovered)):
        if candidate != text:
            indices.append(len(inputs))
            inputs.append(candidate)
        else:
            indices.append(i)

    probabilities = model.predict_proba(inputs)
    classes = list(model.classes_)
    rows = []
    for i, j in enumerate(indices):
        raw = probabilities[i]
        final = probabilities[j]
        raw_label = int(classes[raw.argmax()])
        final_label = int(classes[final.argmax()])
        source = "recovered" if i != j else "model"
        toxic = final_label != 0
        if not toxic:
            toxic, fallback = moderation_decision(originals[i], final_label)
            if fallback == "rule":
                source = fallback
        rows.append({
            "message": originals[i], "class": raw_label, "score": float(raw.max()),
            **{f"p{int(c)}": float(p) for c, p in zip(classes, raw)},
            "model_input": recovered[i], "scan_class": final_label,
            "spelling_changed": i != j, "toxic": toxic, "decision_source": source,
        })
    return pd.DataFrame(rows), (time.perf_counter() - start) * 1000
