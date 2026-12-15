"""Compare smooth context gating and probabilistic kernels to hard tree splits."""
import argparse
import json
import os
from pathlib import Path
from itertools import product

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from benchmark import metrics
from representations import TEMPO, load

OUT=Path(__file__).resolve().parent
EARLY=tuple(i for i,c in enumerate(TEMPO) if "_early_" in c)
LATER=tuple(i for i,c in enumerate(TEMPO) if "_early_" not in c)
GP_VIEWS=["hypothesis2","tempo8","event","phase_path"]


def gate_guess(spec, data, arrays, train, evaluation):
    view, c, width = spec
    if view=="two_fixed":
        z = arrays["hypothesis2"][:,:1]
        pace = arrays["hypothesis2"][:,1:]
    elif view=="gate_all":
        tempo=arrays["tempo"]
        z=tempo[:,EARLY]
        pace=tempo[:,LATER]
    else:
        tempo=arrays["tempo"]
        z=tempo[:,EARLY]
        pace=arrays["event"]
    # The gate is a smooth function of early activity; its scale is learned in training.
    def merged(indices):
        normalized=(z[indices]-center)/scale
        gate=expit(normalized/width)-.5
        later=(pace[indices]-pace_center)/pace_scale
        return np.column_stack([normalized,later,(gate[:,:,None]*later[:,None,:]).reshape(len(indices),-1)])
    center=np.median(z[train],axis=0)
    scale=np.maximum(np.quantile(z[train],.75,axis=0)-np.quantile(z[train],.25,axis=0),.05)
    pace_center=pace[train].mean(0)
    pace_scale=np.maximum(pace[train].std(0),.05)
    classifier=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=500))
    return classifier.fit(merged(train),data.label.to_numpy()[train]).predict(merged(evaluation))


def gp_guess(spec,data,arrays,train,evaluation):
    view,length,kind=spec
    values=arrays[view]
    if kind=="RBF":
        kernel=RBF(length_scale=length*np.sqrt(values.shape[1]),length_scale_bounds="fixed")
    else:
        kernel=Matern(length_scale=length*np.sqrt(values.shape[1]),length_scale_bounds="fixed",nu=1.5)
    classifier=make_pipeline(StandardScaler(),GaussianProcessClassifier(
        kernel=kernel,optimizer=None,max_iter_predict=70,random_state=42))
    return classifier.fit(values[train],data.label.to_numpy()[train]).predict(values[evaluation])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    data,arrays=load()
    dev,held=np.arange(72),np.arange(72,91)
    strata=(data.domain+"/"+data.label).to_numpy()
    banks={
        "soft_gate_preselected":list(product(["two_fixed"],[.1,1.,10.],[.15,.7])),
        "soft_gate_agnostic":list(product(["gate_all","gate_event"],[.1,1.,10.],[.15,.7])),
        "gp_preselected":list(product(["hypothesis2"],[.35,.7,1.4],["RBF","Matern"])),
        "gp_agnostic":list(product(GP_VIEWS[1:],[.35,.7,1.4],["RBF","Matern"])),
    }
    path=OUT/"smooth_frozen.json"

    def predict(name,spec,tr,va):
        return (gp_guess if name.startswith("gp") else gate_guess)(spec,data,arrays,tr,va)

    def select(name,indices,seed):
        folds=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(indices,strata[indices]))
        outputs=[]
        for configuration in banks[name]:
            guesses=np.full(len(indices),"",dtype="<U7")
            for tr,va in folds:
                guesses[va]=predict(name,configuration,indices[tr],indices[va])
            assert np.isin(guesses,["fail","success"]).all()
            val=metrics(data,indices,guesses)
            outputs.append((val["domain_balanced"],val["accuracy"]))
        return banks[name][max(range(len(outputs)),key=outputs.__getitem__)]

    if args.mode=="holdout":
        frozen=json.loads(path.read_text(encoding="utf-8"))
        rows=[{"family":name,"configuration":str(spec),**metrics(data,held,predict(name,spec,dev,held))}
              for name,spec in frozen.items()]
        pd.DataFrame(rows).to_csv(OUT/"smooth_reference_holdout.csv",index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        return
    results=[]
    folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    for name in banks:
        guesses=np.full((5,len(dev)),"",dtype="<U7")
        for fold,(tr,va) in enumerate(folds):
            spec=select(name,dev[tr],42+fold)
            guesses[fold//5,va]=predict(name,spec,dev[tr],dev[va])
        assert np.isin(guesses,["fail","success"]).all()
        results.extend({"family":name,"repeat":i+1,**metrics(data,dev,y)} for i,y in enumerate(guesses))
        print(f"{name} complete",flush=True)
    rows=pd.DataFrame(results)
    rows.to_csv(OUT/"smooth_nested_repeats.csv",index=False)
    path.write_text(json.dumps({name:select(name,dev,42) for name in banks},indent=2),encoding="utf-8")
    print(rows.drop(columns="repeat").groupby("family").mean().to_string())


if __name__=="__main__":
    main()
