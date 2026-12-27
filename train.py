from dataset import prepare
import joblib, pandas as pd, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score,recall_score,f1_score,average_precision_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline

def metrics(name,d,p):
    return dict(model=name,precision=precision_score(d.y,p>=.5,zero_division=0),
        recall=recall_score(d.y,p>=.5),f1=f1_score(d.y,p>=.5),AP=average_precision_score(d.y,p))

def compare(data):
    tr,va,te,sy=data
    v=TfidfVectorizer(max_features=18000,min_df=3,sublinear_tf=True)
    X=v.fit_transform(tr.text)
    V=v.transform(va.text)
    models=dict(NB=MultinomialNB(),Logistic=LogisticRegression(max_iter=500),
        SVM=CalibratedClassifierCV(LinearSVC(random_state=42),cv=3),
        Tree=DecisionTreeClassifier(max_depth=25,random_state=42),
        Forest=RandomForestClassifier(n_estimators=80,n_jobs=4,random_state=42),
        XGB=XGBClassifier(n_estimators=80,max_depth=5,n_jobs=4,random_state=42),
        LightGBM=LGBMClassifier(n_estimators=80,n_jobs=4,verbosity=-1,random_state=42))
    results=[]
    for name,m in models.items():
        m.fit(X,tr.y)
        results.append(metrics(name,va,m.predict_proba(V)[:,1]))
        print(results[-1],flush=True)
    table=pd.DataFrame(results).sort_values('f1',ascending=False)
    table.to_csv('validation.csv',index=False)
    name=table.iloc[0].model
    pipe=Pipeline([('vectorizer',v),('model',models[name])])
    joblib.dump(pipe,'content.joblib')
    report=pd.DataFrame([metrics(name+' '+label,d,pipe.predict_proba(d.text)[:,1]) for label,d in [('test',te),('synthetic',sy)] if len(d)])
    report.to_csv('holdout.csv',index=False)
    pd.Series(models['Forest'].feature_importances_,index=v.get_feature_names_out()).nlargest(30).to_csv('importance.csv')
    return table,report
if __name__=='__main__': print(compare(prepare()))

