"""Test sample balancing and environment-invariant motion representations."""
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from dataclasses import dataclass
from itertools import product
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark import metrics, predict, Candidate
from representations import load

OUT = Path(__file__).resolve().parent


def isometric_log_ratio(tempo):
    # Four compositions sum to 3: two time spans x two joint groups.
    fractions = tempo.reshape(-1, 2, 3, 2).transpose(0,1,3,2)
    log = np.log(fractions.clip(.015))
    first = (log[...,0] - log[...,1]) / np.sqrt(2)
    second = (log[...,0] + log[...,1] - 2*log[...,2]) / np.sqrt(6)
    return np.stack([first,second],axis=-1).reshape(len(tempo),-1)


def timing_contrasts(tempo):
    phase = tempo.reshape(-1,2,3,2)
    early_vs_late = phase[:,:,0] - phase[:,:,2]
    early_wrist_vs_arm = phase[:,:,0,1] - phase[:,:,0,0]
    middle_wrist_vs_arm = phase[:,:,1,1] - phase[:,:,1,0]
    activity_vs_full = phase[:,1] - phase[:,0]
    return np.column_stack([early_vs_late.reshape(len(tempo),-1),early_wrist_vs_arm,
                            middle_wrist_vs_arm, activity_vs_full[:,:2].reshape(len(tempo),-1)])


@dataclass(frozen=True)
class Setup:
    view: str
    model: str
    penalty: float
    invariance: str

    def key(self):
        return f"{self.view}|{self.model}|{self.penalty}|{self.invariance}"


def prepare(arrays):
    arrays["log_ratios"] = isometric_log_ratio(arrays["tempo"])
    arrays["contrasts"] = timing_contrasts(arrays["tempo"])
    arrays["log_with_event"] = np.column_stack([arrays["log_ratios"],arrays["event"]])
    return arrays


def predict_robust(spec, data, arrays, train, validation):
    x = arrays[spec.view]
    scaler = StandardScaler().fit(x[train])
    training, checking = scaler.transform(x[train]), scaler.transform(x[validation])
    label = data.label.to_numpy()[train]
    domain = data.domain.to_numpy()[train]
    both = len(set(domain)) == 2
    if both and spec.invariance == "remove_domain_direction":
        # Estimate the between-environment direction within each outcome in training.
        # Its removal uses no environment value for the scored episode.
        contrasts = []
        for outcome in ("fail","success"):
            contrasts.append(training[(domain=="sim")&(label==outcome)].mean(0)
                             -training[(domain=="real")&(label==outcome)].mean(0))
        direction = np.mean(contrasts,axis=0)
        norm = np.linalg.norm(direction)
        if norm > 1e-10:
            direction /= norm
            training -= np.outer(training @ direction,direction)
            checking -= np.outer(checking @ direction,direction)
    weight = None
    if spec.invariance == "equal_source_label":
        _, inverse, counts = np.unique([f"{d}/{y}" for d,y in zip(domain,label)], return_inverse=True,return_counts=True)
        weight = len(train)/(len(counts)*counts[inverse])
    model = (SVC(C=spec.penalty,gamma="scale") if spec.model=="rbf"
             else LogisticRegression(C=spec.penalty,max_iter=1000))
    return model.fit(training,label,sample_weight=weight).predict(checking)


def candidates():
    return [Setup(*choice) for choice in product(
        ("tempo","log_ratios","contrasts","log_with_event","phase_path"),
        ("rbf","logistic"),(.1,1.,10.),("none","remove_domain_direction","equal_source_label"))]


def fit_selection(bank,data,arrays,train,seed):
    labels = (data.domain + "/" + data.label).to_numpy()[train]
    inner = list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,labels))
    scored = []
    for spec in bank:
        prediction = np.full(len(train),"",dtype="<U7")
        for tr,va in inner:
            prediction[va] = predict_robust(spec,data,arrays,train[tr],train[va])
        score = metrics(data,train,prediction)
        scored.append((score["domain_balanced"],score["accuracy"]))
    return bank[max(range(len(bank)),key=scored.__getitem__)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    data,arrays=load()
    arrays=prepare(arrays)
    dev,held=np.arange(72),np.arange(72,91)
    bank=candidates()
    families=["none","remove_domain_direction","equal_source_label"]
    strata=(data.domain + "/" + data.label).to_numpy()
    path=OUT/"robust_frozen.json"
    if args.mode=="holdout":
        frozen=json.loads(path.read_text(encoding="utf-8"))
        rows=[]
        for family,spec in frozen.items():
            prediction=predict_robust(Setup(**spec),data,arrays,dev,held)
            rows.append({"family":family,"candidate":Setup(**spec).key(),**metrics(data,held,prediction)})
        df=pd.DataFrame(rows)
        df.to_csv(OUT/"robust_reference_holdout.csv",index=False)
        print(df.to_string(index=False))
        return
    nested={name:np.full((5,len(dev)),"",dtype="<U7") for name in families}
    choices=[]
    outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42)
    for fold,(tr,va) in enumerate(outer.split(dev,strata[dev])):
        for name in families:
            subset=[spec for spec in bank if spec.invariance==name]
            choice=fit_selection(subset,data,arrays,dev[tr],42+fold)
            nested[name][fold//5,va]=predict_robust(choice,data,arrays,dev[tr],dev[va])
            choices.append({"fold":fold+1,"family":name,"winner":choice.key()})
        if (fold+1)%5==0:
            print(f"Robust experiment fold {fold+1}/25",flush=True)
    rows=[]
    for name,predictions in nested.items():
        assert np.isin(predictions,["fail","success"]).all()
        rows.extend({"family":name,"repeat":i+1,**metrics(data,dev,row)}
                    for i,row in enumerate(predictions))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"robust_nested_repeats.csv",index=False)
    pd.DataFrame(choices).to_csv(OUT/"robust_nested_choices.csv",index=False)
    frozen={name:vars(fit_selection([s for s in bank if s.invariance==name],data,arrays,dev,42,)) for name in families}
    path.write_text(json.dumps(frozen,indent=2),encoding="utf-8")
    print(df.drop(columns="repeat").groupby("family").mean().to_string())


if __name__=="__main__":
    main()
