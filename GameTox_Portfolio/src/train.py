"""Reproduce the final five-model comparison: python -m src.train."""
from pathlib import Path
import json,time
import pandas as pd
import numpy as np
import joblib,sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from experiments.augmentation import clean,pipeline,distort,metrics,normalize as basic
from src.features import normalize
ROOT=Path(__file__).resolve().parents[1]
VARIANTS=['baseline','balanced','robust','dual_normalized','lightweight']
def load_data():
    tr=clean(pd.read_csv(ROOT/'data/processed/expanded_split/train.txt',keep_default_na=False));va=clean(pd.read_csv(ROOT/'data/processed/expanded_split/validation.txt',keep_default_na=False));te=clean(pd.read_csv(ROOT/'data/raw/test.txt',keep_default_na=False))
    known=set(tr.message)|set(va.message)
    for f in ['train.txt','validation.txt','test.txt']:
        known.update(pd.read_csv(ROOT/'data/raw'/f,keep_default_na=False).message.map(basic))
    ext=clean(pd.read_csv(ROOT/'data/raw/larger_test.txt',keep_default_na=False));ext=ext[~ext.message.isin(known)].reset_index(drop=True)
    assert not set(tr.message)&set(va.message) and not set(tr.message)&set(te.message) and not set(va.message)&set(te.message)
    return {'train':tr,'validation':va,'original_test_development':te,'external_development':ext}
def fit(name,df):
    model=pipeline('balanced' if name=='balanced' else None)
    if name=='dual_normalized':
        from sklearn.base import clone
        raw=model.named_steps['features']; normalized=clone(raw).set_params(preprocessor=normalize)
        model.set_params(features=FeatureUnion([('raw',raw),('normalized',normalized)]))
    if name=='lightweight':model.set_params(model=LogisticRegression(C=10,max_iter=2000,random_state=42))
    if name=='robust':
        extra=df.sample(frac=.45,random_state=42).copy();extra['message']=[distort(m,['repeat','leet','punct'][i%3]) for i,m in enumerate(extra.message)]
        extra=clean(extra[~extra.message.isin(df.message)]);df=pd.concat([df,extra],ignore_index=True)
    return model.fit(df.message,df.target)
def main():
    out=ROOT/'results';data=load_data();tr=data['train'];va=data['validation']
    audit={k:{'n':len(v),'counts':{str(i):int((v.target==i).sum()) for i in range(3)}} for k,v in data.items()}
    audit['exact_overlap']={k:len(set(tr.message)&set(v.message)) for k,v in data.items() if k!='train'}
    audit['normalized_overlap_diagnostic']={k:len(set(tr.message.map(normalize))&set(v.message.map(normalize))) for k,v in data.items() if k!='train'}
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2))
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(tr.message,tr.target));cv=[];ev=[];rob=[];cm=[];lat=[]
    for name in VARIANTS:
        for i,(a,b) in enumerate(folds):
            m=fit(name,tr.iloc[a]);v=tr.iloc[b];cv.append({'model':name,'fold':i,**metrics(v.target,m.predict(v.message))})
        m=fit(name,tr)
        for split,v in data.items():
            p=m.predict(v.message);ev.append({'model':name,'split':split,**metrics(v.target,p)})
            for i,row in enumerate(confusion_matrix(v.target,p,labels=[0,1,2])):cm.append({'model':name,'split':split,'actual':i,**{f'pred{j}':int(n) for j,n in enumerate(row)}})
            if split=='train':continue
            for kind in ['repeat','leet','punct']:
                changed=v.message.map(lambda s:distort(s,kind));mask=changed.ne(v.message).to_numpy();q=m.predict(changed[mask]);y=v.target[mask];rob.append({'model':name,'split':split,'distortion':kind,'n':int(mask.sum()),'clean_f1':metrics(y,p[mask])['macro_f1'],'distorted_f1':metrics(y,q)['macro_f1'],'flip_rate':float(np.mean(q!=p[mask]))})
        path=ROOT/'models'/f'{name}.joblib';joblib.dump(m,path,compress=3);times=[]
        for msg in va.message.iloc[:50]:
            start=time.perf_counter();m.predict([msg]);times.append((time.perf_counter()-start)*1000)
        lat.append({'model':name,'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),'size_kib':path.stat().st_size/1024})
        print(name,'complete',flush=True)
    pd.DataFrame(cv).to_csv(out/'cv_folds.csv',index=False);pd.DataFrame(cv).groupby('model',as_index=False).mean(numeric_only=True).drop(columns='fold').to_csv(out/'cv_summary.csv',index=False)
    for file,rows in [('evaluation',ev),('robustness',rob),('confusion',cm),('latency',lat)]:pd.DataFrame(rows).to_csv(out/f'{file}.csv',index=False)
    (out/'run_metadata.json').write_text(json.dumps({'seed':42,'folds':3,'sklearn':sklearn.__version__,'note':'All holdouts previously examined; no independent final test.'},indent=2))
if __name__=='__main__':main()
