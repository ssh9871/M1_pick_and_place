"""Test decision thresholds learned solely from cross-fitted training predictions."""
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import argparse
import json
import numpy as np
import pandas as pd
from itertools import product
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from benchmark import metrics
from pair_ablation import build
from domain_robust import timing_contrasts
from representations import load

OUT=Path(__file__).resolve().parent
HEADS={
    "pair_rbf": (["hypothesis2"], [.1,1.,10.]),
    "pair_qda": (["hypothesis2"], [.1,.5,.9]),
    "tempo_rbf": (["tempo","tempo8"], [.1,1.,10.]),
    "contrast_logit": (["contrasts"], [.1,1.,10.]),
}


def fit_score(name,spec,data,arrays,train,evaluation):
    view,c=spec
    x=arrays[view]
    label=data.label.to_numpy()[train]
    if name=="pair_qda":
        model=build("pair_qda",c)
    else:
        base=LogisticRegression(C=c,max_iter=500) if name=="contrast_logit" else SVC(C=c,gamma="scale")
        model=make_pipeline(StandardScaler(),base)
    model.fit(x[train],label)
    output=model.decision_function(x[evaluation]) if hasattr(model,"decision_function") else (
        model.predict_proba(x[evaluation])[:,1]-.5)
    return output


def candidate(data,arrays,head,train,seed,tune_threshold):
    strata=(data.domain+"/"+data.label).to_numpy()[train]
    folds=list(StratifiedKFold(4,shuffle=True,random_state=seed).split(train,strata))
    grid=product(*HEADS[head])
    best=None
    for spec in grid:
        oof=np.full(len(train),np.nan)
        for tr,val in folds:
            oof[val]=fit_score(head,spec,data,arrays,train[tr],train[val])
        assert np.isfinite(oof).all()
        cutoffs=[0.]
        if tune_threshold:
            cutoffs.extend(np.quantile(oof,[.3,.4,.5,.6,.7]))
        for threshold in cutoffs:
            result=metrics(data,train,np.where(oof>=threshold,"success","fail"))
            key=(result["domain_balanced"],result["accuracy"],-abs(threshold))
            if best is None or key>best[0]:
                best=(key,spec,float(threshold))
    return best[1],best[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    data,arrays=load()
    arrays["contrasts"]=timing_contrasts(arrays["tempo"])
    dev,held=np.arange(72),np.arange(72,91)
    frozen=OUT/"threshold_frozen.json"
    if args.mode=="holdout":
        plan=json.loads(frozen.read_text(encoding="utf-8"))
        out=[]
        for name,tuned,spec,threshold in plan:
            y=np.where(fit_score(name,spec,data,arrays,dev,held)>=threshold,"success","fail")
            out.append({"model":name,"threshold_tuned":tuned,"threshold":threshold,**metrics(data,held,y)})
        frame=pd.DataFrame(out)
        frame.to_csv(OUT/"threshold_reference_holdout.csv",index=False)
        print(frame.to_string(index=False))
        return
    strata=(data.domain+"/"+data.label).to_numpy()
    outer=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    rows,selected=[],[]
    for name,tuned in product(HEADS,(False,True)):
        guesses=np.full((5,len(dev)),"",dtype="<U7")
        for fold,(tr,va) in enumerate(outer):
            spec,threshold=candidate(data,arrays,name,dev[tr],42+fold,tuned)
            output=fit_score(name,spec,data,arrays,dev[tr],dev[va])
            guesses[fold//5,va]=np.where(output>=threshold,"success","fail")
            selected.append({"model":name,"threshold_tuned":tuned,"fold":fold+1,
                             "setting":str(spec),"threshold":threshold})
        assert np.isin(guesses,["fail","success"]).all()
        rows.extend({"model":name,"threshold_tuned":tuned,"repeat":i+1,**metrics(data,dev,row)}
                    for i,row in enumerate(guesses))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"threshold_nested_repeats.csv",index=False)
    pd.DataFrame(selected).to_csv(OUT/"threshold_nested_choices.csv",index=False)
    frozen.write_text(json.dumps([[name,tuned,*candidate(data,arrays,name,dev,42,tuned)]
                                  for name,tuned in product(HEADS,(False,True))],indent=2),encoding="utf-8")
    print(frame.drop(columns="repeat").groupby(["model","threshold_tuned"]).mean().to_string())


if __name__=="__main__":
    main()
