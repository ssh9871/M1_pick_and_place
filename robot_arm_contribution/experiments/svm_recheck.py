"""Reconstruct the historical six-feature SVM and compare kernel widths fairly."""
import os
from pathlib import Path
from itertools import product

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from benchmark import metrics
from representations import SOURCE, TEMPO

OUT=Path(__file__).resolve().parent
VIEWS={"elapsed6":TEMPO[:6],"activity6":TEMPO[6:],"tempo12":TEMPO,
       "preselected2":["motion_early_arm","elapsed_middle_wrist"]}
CONFIGS=list(product((.3,1.,3.,10.),(.01,.1,"scale")))


def predict(data, configurations, train, target):
    view,c,gamma=configurations
    x=data[VIEWS[view]].to_numpy()
    y=data.label.to_numpy()
    return make_pipeline(StandardScaler(),SVC(C=c,gamma=gamma)).fit(x[train],y[train]).predict(x[target])


def select(data,tree_view,train,seed):
    criteria=(data.domain+"/"+data.label).to_numpy()[train]
    folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,criteria))
    scores=[]
    views=list(VIEWS)[:3] if tree_view=="select_unrestricted_views" else [tree_view]
    candidates=list(product(views,CONFIGS))
    for view,(c,gamma) in candidates:
        guesses=np.full(len(train),"",dtype="<U7")
        for tr,va in folds:
            guesses[va]=predict(data,(view,c,gamma),train[tr],train[va])
        out=metrics(data,train,guesses)
        scores.append((out["domain_balanced"],out["accuracy"]))
    view,(c,gamma)=candidates[max(range(len(scores)),key=scores.__getitem__)]
    return view,c,gamma


def main():
    root=SOURCE/"results"
    data=pd.concat([pd.read_csv(root/"preprocessing/features.csv"),pd.read_csv(root/"preprocessing/test_features.csv")],
                   ignore_index=True)
    dev,held=np.arange(72),np.arange(72,91)
    previous=pd.read_csv(root/"classification/event_preprocessing_comparison.csv")
    recorded=previous[(previous.preprocessing=="elapsed_thirds")&(previous.domain=="all")].iloc[0]
    historical=("elapsed6",float(recorded.C),float(recorded.gamma))
    actual=metrics(data,held,predict(data,historical,dev,held))
    print("Historical SVM rerun",historical,actual,flush=True)
    for k,left in [("accuracy","accuracy"),("balanced","balanced_accuracy"),("fail_correct","fail_as_fail")]:
        if not np.isclose(actual[k],recorded[left]):
            print(f"Historical definition differs: {k} replay {actual[k]} vs stored {recorded[left]}",flush=True)

    names=["elapsed6_historical_parameters","elapsed6","activity6","tempo12","preselected2","select_unrestricted_views"]
    def config(name, train, seed):
        return historical if name=="elapsed6_historical_parameters" else select(data,name,train,seed)
    strata=(data.domain+"/"+data.label).to_numpy()
    rows,stored=[],[]
    folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    for name in names:
        guesses=np.full((5,len(dev)),"",dtype="<U7")
        for fold,(tr,va) in enumerate(folds):
            guesses[fold//5,va]=predict(data,config(name,dev[tr],42+fold),dev[tr],dev[va])
        assert np.isin(guesses,["fail","success"]).all()
        rows.extend({"variant":name,"repeat":i+1,**metrics(data,dev,prediction)}
                    for i,prediction in enumerate(guesses))
        spec=config(name,dev,42)
        stored.append({"variant":name,"config":str(spec),**metrics(data,held,predict(data,spec,dev,held))})
        print(name,"CV complete",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"svm_width_nested_repeats.csv",index=False)
    pd.DataFrame(stored).to_csv(OUT/"svm_width_reference_holdout.csv",index=False)
    print(pd.DataFrame(rows).drop(columns="repeat").groupby("variant").mean().to_string(),flush=True)

    history=pd.read_csv(root/"classification/classification_split_sensitivity.csv")
    rows=[]
    for split in history.itertuples():
        mask=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train,test=np.flatnonzero(~mask),np.flatnonzero(mask)
        for name in names:
            spec=config(name,train,split.seed)
            rows.append({"seed":split.seed,"variant":name,**metrics(data,test,predict(data,spec,train,test))})
        if split.seed%20==0:
            print(f"SVM width split {split.seed} complete",flush=True)
    pd.DataFrame(rows).to_csv(OUT/"svm_width_resplits.csv",index=False)
    print(pd.DataFrame(rows).query("seed != 42").drop(columns="seed").groupby("variant").mean().to_string(),flush=True)


if __name__=="__main__":
    main()
