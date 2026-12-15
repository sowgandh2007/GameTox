"""GameTox controlled augmentation experiment. Run from repository root.
python upgrade.py --root .   # original project
python upgrade.py --pilot /path/to/tagged-data.csv  # separate group-held-out pilot
"""
import argparse, re, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, precision_score

SEED=42
LABELS=[0,1,2]

def normalize(s): return str(s).lower().strip()

def clean(df):
    df=df.rename(columns={'text':'message'}).copy()
    df['message']=df.message.map(normalize)
    df['target']=pd.to_numeric(df.target,errors='coerce')
    df=df[df.target.isin(LABELS)&df.message.ne('')].copy()
    df['target']=df.target.astype(int)
    conflicts=df.groupby('message').target.nunique()
    return df[~df.message.isin(conflicts[conflicts>1].index)].drop_duplicates('message').reset_index(drop=True)

def synthetic_data():
    # Fictional, non-identity-directed personal abuse; provisional class 2 labels.
    subjects=['you','our carry','our support','this mid player','our jungler','our tank','our sniper','our teammate','our offlaner','our healer']
    templates=[
        '{s} are a worthless piece of trash', '{s} make this match absolutely miserable',
        'nobody wants {s} on this team, get lost', 'shut up {s}, you are a pathetic idiot',
        'uninstall already {s}, you ruin every game', 'go away {s}, you are an absolute disgrace',
        'everyone is sick of {s}, get the hell out', 'what a disgusting excuse for a teammate: {s}',
        'stop talking {s}, you are a useless piece of garbage', 'i despise playing with {s}, absolute scum',
        '{s} should never be allowed on a team again, utter garbage', 'fuck off {s}, nobody wants you here',
        'you pathetic clown, get out of my match {s}', 'i hate having {s} here, fucking worthless',
        'shut your damn mouth {s}, absolute trash', 'get the fuck out of this lobby {s}',
        'you miserable piece of shit, leave the game {s}', 'fuck you {s}, you ruin everything',
        'you are a fucking disgrace {s}', 'get lost you fucking idiot {s}',
        'you are a complete waste of a team slot {s}', 'nobody can stand you {s}, shut the fuck up',
        'you disgusting idiot {s}, never queue again', 'you are fucking unbearable {s}, just leave'
    ]
    rows=[]
    for i,t in enumerate(templates):
        for s in subjects:
            m=t.format(s=s)
            if s!='you': m=m.replace(s+' are',s+' is').replace(s+' make',s+' makes')
            rows.append((m,2,'synthetic_template',i))
    return pd.DataFrame(rows,columns=['message','target','source','template_id']).drop_duplicates('message')

def pipeline(weight=None):
    return Pipeline([('features',TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),max_features=3000,min_df=2,max_df=.95,sublinear_tf=True)),('selector',SelectPercentile(chi2,percentile=50)),('model',ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_depth=None,class_weight=weight,random_state=SEED,n_jobs=2))])

def metrics(y,p):
    r=recall_score(y,p,labels=LABELS,average=None,zero_division=0)
    pr=precision_score(y,p,labels=LABELS,average=None,zero_division=0)
    return {'accuracy':accuracy_score(y,p),'macro_f1':f1_score(y,p,labels=LABELS,average='macro',zero_division=0),'recall0':r[0],'recall1':r[1],'recall2':r[2],'precision2':pr[2]}

def distort(s,kind):
    # Deliberately deterministic transformations; labels are inherited, not re-annotated.
    if kind=='repeat': return re.sub(r'[aeiou]',lambda m:m.group()*2,s,count=1)
    if kind=='leet': return s.translate(str.maketrans({'a':'4','e':'3','i':'1','o':'0','s':'5'}))
    if kind=='punct': return re.sub(r'\b[a-z]{4,}\b',lambda m:'.'.join(m.group()),s,count=1)
    return s

def train_variant(df,syn,name,heldout):
    model=pipeline('balanced' if name=='balanced' else None)
    if name.startswith('synthetic'):
        n=int(name.split('_')[1]); extra=syn[~syn.message.isin(set(df.message)|heldout)].sample(n=min(n,len(syn[~syn.message.isin(set(df.message)|heldout)])),random_state=SEED)
        df=pd.concat([df,extra],ignore_index=True)
    if name.startswith('robust'):
        # Preserve all three labels and augment only within the training fold.
        extra=df.sample(frac=.45,random_state=SEED).copy()
        extra['message']=[distort(m,['repeat','leet','punct'][i%3]) for i,m in enumerate(extra.message)]
        extra=extra[~extra.message.isin(set(df.message)|heldout)].drop_duplicates('message')
        df=pd.concat([df,extra],ignore_index=True)
    return model.fit(df.message,df.target)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--pilot');p.add_argument('--out',default='gametox_upgrade_results');a=p.parse_args()
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    syn=synthetic_data();syn.to_csv(out/'synthetic_class2.csv',index=False)
    if a.pilot:
        all_data=clean(pd.read_csv(a.pilot,keep_default_na=False)); splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
        tr,te=next(splitter.split(all_data.message,all_data.target,all_data.match)); train=all_data.iloc[tr].reset_index(drop=True); val=all_data.iloc[te].reset_index(drop=True)
        folds=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(train.message,train.target,train.match)); external=None
        assert not set(train.match)&set(val.match)
    else:
        train=clean(pd.read_csv(root/'data/processed/expanded_split/train.txt',keep_default_na=False));val=clean(pd.read_csv(root/'data/processed/expanded_split/validation.txt',keep_default_na=False))
        folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED).split(train.message,train.target)); external=None
        extpath=root/'data/raw/larger_test.txt'
        if extpath.exists():
            external=clean(pd.read_csv(extpath,keep_default_na=False)); known=set(train.message)|set(val.message)
            for f in ['train.txt','validation.txt','test.txt']:
                known.update(pd.read_csv(root/'data/raw'/f,keep_default_na=False).message.map(normalize))
            external=external[~external.message.isin(known)].reset_index(drop=True)
    assert not set(train.message)&set(val.message)
    heldout=set(val.message)|(set(external.message) if external is not None else set())
    print('Train/holdout:',len(train),len(val),'synthetic:',len(syn),flush=True)
    variants=['baseline','balanced','synthetic_120','synthetic_240','robust']; cvrows=[]
    for name in variants:
        for fold,(tr,te) in enumerate(folds):
            a1,b=train.iloc[tr],train.iloc[te];model=train_variant(a1,syn,name,heldout|set(b.message));cvrows.append({'variant':name,'fold':fold,**metrics(b.target,model.predict(b.message))})
        print(name,'CV complete',flush=True)
    cv=pd.DataFrame(cvrows);cv.to_csv(out/'cv_folds.csv',index=False);summary=cv.groupby('variant').mean(numeric_only=True).drop(columns='fold');summary.to_csv(out/'cv_summary.csv');print(summary.round(4).to_string(),flush=True)
    # selection: among candidates within .01 of baseline macro F1, prioritize class2 recall
    base=summary.loc['baseline','macro_f1'];eligible=summary[summary.macro_f1>=base-.01];chosen=eligible.sort_values(['recall2','macro_f1'],ascending=False).index[0]
    print('CV-selected candidate:',chosen,flush=True)
    rows=[];rob=[]
    for name in dict.fromkeys(['baseline',chosen,'robust','balanced']):
        model=train_variant(train,syn,name,heldout); pred=model.predict(val.message);rows.append({'variant':name,'split':'holdout',**metrics(val.target,pred)});print(name,confusion_matrix(val.target,pred,labels=LABELS),flush=True)
        for kind in ['repeat','leet','punct']:
            changed=val.message.map(lambda s:distort(s,kind)); mask=changed.ne(val.message);yy=val.target[mask];clean_pred=pred[mask.to_numpy()]; pert=model.predict(changed[mask]);rob.append({'variant':name,'distortion':kind,'n':int(mask.sum()),'clean_f1':metrics(yy,clean_pred)['macro_f1'],'distorted_f1':metrics(yy,pert)['macro_f1'],'prediction_flip_rate':float(np.mean(clean_pred!=pert))})
        if external is not None and len(external): rows.append({'variant':name,'split':'external_development',**metrics(external.target,model.predict(external.message))})
        joblib.dump(model,out/f'{name}.pkl',compress=3)
    pd.DataFrame(rows).to_csv(out/'holdout_results.csv',index=False);pd.DataFrame(rob).to_csv(out/'robustness.csv',index=False); print(pd.DataFrame(rows).round(4).to_string(index=False));print(pd.DataFrame(rob).round(4).to_string(index=False))
    (out/'metadata.json').write_text(json.dumps({'mode':'GOSU pilot' if a.pilot else 'original project','selected':chosen,'train':len(train),'holdout':len(val),'synthetic':len(syn),'note':'Synthetic labels provisional; holdout not independent of historical project use. Do not deploy automatically.'},indent=2))
if __name__=='__main__': main()
