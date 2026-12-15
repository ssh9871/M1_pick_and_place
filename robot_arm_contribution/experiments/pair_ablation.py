"""Test which assumptions matter for the strongest two-input non-tree alternative."""
import os
from pathlib import Path
import argparse
import json
from itertools import product

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC

from benchmark import metrics, Candidate, predict
from representations import load

OUT = Path(__file__).resolve().parent
PAIRS = {
    "early_only": ("linear", (0,)), "wrist_only": ("linear", (1,)),
    "pair_additive": ("linear", (0,1)), "pair_additive_spline": ("spline", (0,1)),
    "pair_interaction": ("interaction", (0,1)), "pair_hinge": ("hinge", (0,1)),
    "pair_rbf": ("rbf", (0,1)), "pair_qda": ("qda", (0,1)),
}
AUGMENTATION = ("none", "duplicate", "mixup")


def build(name, c):
    kind, columns = PAIRS[name]
    if kind == "rbf":
        return make_pipeline(StandardScaler(), SVC(C=c,gamma="scale"))
    if kind == "qda":
        return make_pipeline(StandardScaler(),QuadraticDiscriminantAnalysis(solver="eigen",shrinkage=c))
    steps=[StandardScaler()]
    if kind in ("spline","hinge"):
        steps.append(SplineTransformer(n_knots=3,degree=1,include_bias=False))
    if kind in ("interaction","hinge"):
        steps.append(PolynomialFeatures(2,interaction_only=True,include_bias=False))
    if len(steps)>1:
        steps.append(StandardScaler())
    steps.append(LogisticRegression(C=c,max_iter=800))
    return make_pipeline(*steps)


def predict_pair(name, setting, data, arrays, train, unknown):
    c,augmentation=setting
    _, columns=PAIRS[name]
    frozen=arrays["hypothesis2"]
    x=frozen[np.ix_(train,columns)]
    y=data.label.to_numpy()[train]
    weights={}
    if augmentation!="none":
        synthetic=x.copy()
        if augmentation=="mixup":
            groups=(data.domain+"/"+data.label).to_numpy()[train]
            for i in range(len(x)):
                eligible=np.flatnonzero((groups==groups[i]) & (np.arange(len(x))!=i))
                if len(eligible):
                    distance=np.linalg.norm(x[eligible]-x[i],axis=1)
                    donor=eligible[np.argmin(distance)]
                    synthetic[i]=.9*x[i]+.1*x[donor]
        x=np.concatenate([x,synthetic])
        y=np.tile(y,2)
        # Preserve effective total SVM sample weight across these three conditions.
        weights["svc__sample_weight"]=np.full(len(y),.5)
    estimator=build(name,c)
    return estimator.fit(x,y,**weights).predict(frozen[np.ix_(unknown,columns)])


def select(name, augmentation, data, arrays, indices, seed):
    values = [.1,.5,.9] if name=="pair_qda" else [.03,.3,3.] if name!="pair_rbf" else [.1,1.,10.]
    strata=(data.domain+"/"+data.label).to_numpy()[indices]
    splits=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(indices,strata))
    scored=[]
    for c in values:
        predicted=np.full(len(indices),"",dtype="<U7")
        for train,test in splits:
            predicted[test]=predict_pair(name,(c,augmentation),data,arrays,indices[train],indices[test])
        assert np.isin(predicted,["success","fail"]).all()
        result=metrics(data,indices,predicted)
        scored.append((result["domain_balanced"],result["accuracy"]))
    return values[max(range(len(scored)),key=scored.__getitem__)],augmentation


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    data,arrays=load()
    dev,held=np.arange(72),np.arange(72,91)
    settings_path=OUT/"pair_frozen.json"
    if args.mode=="holdout":
        specs=json.loads(settings_path.read_text(encoding="utf-8"))
        rows=[]
        for key, setting in specs.items():
            name,aug=key.split("|")
            prediction=predict_pair(name,setting,data,arrays,dev,held)
            rows.append({"candidate":key,**metrics(data,held,prediction)})
        frame=pd.DataFrame(rows)
        frame.to_csv(OUT/"pair_reference_holdout.csv",index=False)
        print(frame.to_string(index=False))
        return
    configs=[(name,"none") for name in PAIRS]+[("pair_rbf",aug) for aug in AUGMENTATION[1:]]
    strata=(data.domain+"/"+data.label).to_numpy()
    folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    rows=[]
    for name,aug in configs:
        guesses=np.full((5,len(dev)),"",dtype="<U7")
        for fold,(train,test) in enumerate(folds):
            setting=select(name,aug,data,arrays,dev[train],42+fold)
            guesses[fold//5,test]=predict_pair(name,setting,data,arrays,dev[train],dev[test])
        assert np.isin(guesses,["fail","success"]).all()
        rows.extend({"candidate":name+"|"+aug,"repeat":i+1,**metrics(data,dev,prediction)}
                    for i,prediction in enumerate(guesses))
    frozen={f"{name}|{aug}":select(name,aug,data,arrays,dev,42) for name,aug in configs}
    settings_path.write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    report=pd.DataFrame(rows)
    report.to_csv(OUT/"pair_nested_repeats.csv",index=False)
    print(report.drop(columns="repeat").groupby("candidate").mean().sort_values(
        "domain_balanced",ascending=False).to_string())

    # Refit on all rows outside three consecutive ID chunks per source.
    blocks=np.full(len(data),-1,int)
    for domain in ["real","sim"]:
        inds=np.flatnonzero(data.domain.eq(domain))
        inds=inds[np.argsort(data.iloc[inds].episode_index.to_numpy())]
        for i, group in enumerate(np.array_split(inds,3)):
            blocks[group]=i
    far=[]
    for name in ("tree_reference","pair_rbf","pair_hinge"):
        guesses=np.full(len(data),"",dtype="<U7")
        for block in range(3):
            train,test=np.flatnonzero(blocks!=block),np.flatnonzero(blocks==block)
            if name=="tree_reference":
                guesses[test]=predict(Candidate("tree","tempo","tree"),data,arrays,train,test)
            else:
                configuration=select(name,"none",data,arrays,train,42+block)
                guesses[test]=predict_pair(name,configuration,data,arrays,train,test)
        far.append({"candidate":name,**metrics(data,np.arange(len(data)),guesses)})
    pd.DataFrame(far).to_csv(OUT/"blocked_id_diagnostic.csv",index=False)


if __name__=="__main__":
    main()
