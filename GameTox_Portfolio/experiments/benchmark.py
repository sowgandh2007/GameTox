"""Reconstructed 13-algorithm benchmark. Not identical to the missing original notebook.
Run from root: python -m experiments.benchmark. Results do not overwrite historical evidence.
"""
import time
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold,cross_validate
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB,ComplementNB
from sklearn.linear_model import LogisticRegression,SGDClassifier
from sklearn.svm import LinearSVC,SVC
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier,AdaBoostClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from src.train import load_data,ROOT

def main():
    d=load_data()['train'];seed=42
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.95,max_features=3000,sublinear_tf=True)
    char=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,5),min_df=2,max_df=.95,max_features=3000,sublinear_tf=True)
    features={'word':word,'character':char,'combined':FeatureUnion([('word',word),('char',char)])}
    models={'Dummy':DummyClassifier(strategy='most_frequent'),'MultinomialNB':MultinomialNB(),'ComplementNB':ComplementNB(),'LogisticRegression':LogisticRegression(max_iter=2000,class_weight='balanced',random_state=seed),'LinearSVM':LinearSVC(class_weight='balanced',random_state=seed),'KernelSVM':SVC(class_weight='balanced',random_state=seed),'RandomForest':RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=2),'ExtraTrees':ExtraTreesClassifier(n_estimators=100,random_state=seed,n_jobs=2),'GradientBoosting':GradientBoostingClassifier(random_state=seed),'AdaBoost':AdaBoostClassifier(random_state=seed),'SGD':SGDClassifier(random_state=seed,class_weight='balanced'),'KNN':KNeighborsClassifier(n_neighbors=5),'MLP':MLPClassifier(hidden_layer_sizes=(32,16),alpha=.01,max_iter=200,early_stopping=True,random_state=seed)}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed);rows=[]
    for name,model in models.items():
        for rep,vec in features.items():
            start=time.perf_counter();p=Pipeline([('features',clone(vec)),('model',clone(model))]);scores=cross_validate(p,d.message,d.target,cv=cv,scoring=['accuracy','f1_macro'],n_jobs=1,return_train_score=True,error_score='raise');rows.append({'model':name,'features':rep,'cv_accuracy':scores['test_accuracy'].mean(),'cv_macro_f1':scores['test_f1_macro'].mean(),'train_accuracy':scores['train_accuracy'].mean(),'seconds':time.perf_counter()-start});pd.DataFrame(rows).sort_values('cv_macro_f1',ascending=False).to_csv(ROOT/'results/reconstructed_benchmark.csv',index=False);print(name,rep,flush=True)
if __name__=='__main__':main()
