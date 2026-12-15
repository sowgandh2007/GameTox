"""Shared prediction API. Load only model files you trust."""
from pathlib import Path
import time
import re
import unicodedata
import joblib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
MODES={'Standard':'baseline','Lightweight':'lightweight','Robust augmentation':'robust','Dual normalization':'dual_normalized','Balanced':'balanced'}

MODES.update({'Binary Extra Trees':'binary','Binary + feedback':'binary_feedback'})

def load_model(name):
    if MODES[name] in ('binary','binary_feedback'):
        from src.binary_model import train_binary
        return train_binary(feedback=MODES[name]=='binary_feedback')
    return joblib.load(ROOT/'models'/f'{MODES[name]}.joblib')

# Narrow shared moderation rule for ambiguous @ substitutions in "noob".
# Keep the model prediction and probabilities intact for evaluation.
OBFUSCATED_INSULT = re.compile(r"(?<![\w@])n(?=[o0@]*@)[o0@]{2,}b(?![\w@])")

def moderation_decision(text, predicted_class):
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    if OBFUSCATED_INSULT.search(normalized):
        return True, "rule"
    return int(predicted_class) != 0, "model"

def classify(model,messages):
    texts=[str(m).lower().strip() for m in messages]
    if not texts or any(not m for m in texts):raise ValueError('Messages cannot be blank.')
    start=time.perf_counter()
    probs=model.predict_proba(texts)
    elapsed=(time.perf_counter()-start)*1000
    classes=list(model.classes_)
    result=[]
    for original,p in zip(messages,probs):
        i=int(p.argmax());row={'message':str(original),'class':int(classes[i]),'score':float(p[i])}
        row.update({f'p{int(c)}':float(v) for c,v in zip(classes,p)})
        row['toxic'], row['decision_source'] = moderation_decision(original, row['class'])
        result.append(row)
    return pd.DataFrame(result),elapsed
