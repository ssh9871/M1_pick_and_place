"""Test whether common physical-time sampling improves real/sim classification."""
import os
from pathlib import Path
import argparse
import json
import sys
from itertools import product

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from benchmark import metrics
from representations import SOURCE, TEMPO, EVENT, interpolate

OUT=Path(__file__).resolve().parent
SAMPLERS=("original","hz8","hz6","hz6_lowpass","hz5_lowpass")
VIEWS={"tempo":TEMPO, "release":EVENT,
       "mixed_compact":["elapsed_early_arm","elapsed_middle_arm","elapsed_early_wrist","elapsed_middle_wrist",
                        "motion_early_arm","motion_early_wrist","release_arm_braking","release_wrist_braking",
                        "release_wrist_opening_overlap","carry_grip_variation"]}


def build(pre,data):
    tables={"original":data}
    for mapping in SAMPLERS[1:]:
        tables[mapping]=[]
    for row in data.to_dict("records"):
        original=pre.read_episode(pre.episode_path(row),row[pre.DOMAIN])
        time=original.timestamp.to_numpy()
        columns=[name for name in original.columns if name.startswith(pre.OBSERVATION)]
        joints=original[columns].to_numpy()
        for method in SAMPLERS[1:]:
            frequency=int(method[2])
            # Endpoint included. Real and simulated logs both start at time zero.
            grid=np.linspace(time[0],time[-1],max(7,round((time[-1]-time[0])*frequency)+1))
            if method.endswith("lowpass"):
                source_grid=np.linspace(time[0],time[-1],round((time[-1]-time[0])*60)+1)
                smooth=gaussian_filter1d(interpolate(time,joints,source_grid),.12*60,axis=0,mode="nearest")
                values=interpolate(source_grid,smooth,grid)
            else:
                values=interpolate(time,joints,grid)
            rec=pd.DataFrame(values,columns=columns)
            rec["timestamp"]=grid
            tables[method].append(pre.extract_features(rec))
    for method, rows in tables.items():
        if method!="original":
            tables[method]=pd.DataFrame(rows)
    arrays={(method,view):df[cols].to_numpy() for method,df in tables.items() for view,cols in VIEWS.items()}
    assert all(np.isfinite(x).all() for x in arrays.values())
    return arrays


def estimate(spec,data,arrays,train,test):
    sampler,view,head,c=spec
    values=arrays[sampler,view]
    classifier=SVC(C=c,gamma="scale") if head=="rbf" else LogisticRegression(C=c,max_iter=800)
    return make_pipeline(StandardScaler(), classifier).fit(
        values[train],data.label.to_numpy()[train]).predict(values[test])


def choose(bank,data,arrays,train,seed):
    strata=(data.domain+"/"+data.label).to_numpy()[train]
    inner=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,strata))
    scores=[]
    for spec in bank:
        prediction=np.full(len(train),"",dtype="<U7")
        for sub_train,sub_test in inner:
            prediction[sub_test]=estimate(spec,data,arrays,train[sub_train],train[sub_test])
        acc=metrics(data,train,prediction)
        scores.append((acc["domain_balanced"],acc["accuracy"]))
    return bank[max(range(len(scores)),key=scores.__getitem__)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout","resplit"])
    args=parser.parse_args()
    sys.path.insert(0,str(SOURCE))
    import preprocess as pre
    reports=SOURCE/"results/preprocessing"
    data=pd.concat([pd.read_csv(reports/"features.csv"),pd.read_csv(reports/"test_features.csv")],ignore_index=True)
    dev,held=np.arange(72),np.arange(72,91)
    arrays=build(pre,data)
    bank={name:list(product([name],VIEWS,["rbf","logistic"],[.1,1.,10.])) for name in SAMPLERS}
    frozen=OUT/"cadence_frozen.json"
    if args.mode=="resplit":
        history=pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
        fixed_five_hz = json.loads(frozen.read_text(encoding="utf-8"))["hz5_lowpass"]
        rows=[]
        for split in history.itertuples():
            mask=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            tr,va=np.flatnonzero(~mask),np.flatnonzero(mask)
            for name in ("original","hz5_lowpass","hz6_lowpass"):
                spec=choose(bank[name],data,arrays,tr,split.seed)
                rows.append({"seed":split.seed,"sampler":name,"configuration":str(spec),
                             **metrics(data,va,estimate(spec,data,arrays,tr,va))})
            rows.append({"seed": split.seed, "sampler": "hz5_lowpass_fixed", "configuration": str(fixed_five_hz),
                         **metrics(data, va, estimate(fixed_five_hz, data, arrays, tr, va))})
            if split.seed%20==0:
                print(f"Cadence split {split.seed} complete",flush=True)
        frame=pd.DataFrame(rows)
        frame.to_csv(OUT/"cadence_resplits.csv",index=False)
        print(frame[frame.seed.ne(42)].drop(columns="seed").groupby("sampler").mean(numeric_only=True).to_string())
        return
    if args.mode=="holdout":
        selections=json.loads(frozen.read_text(encoding="utf-8"))
        results=[{"sampler":name,"configuration":str(spec),**metrics(
            data,held,estimate(spec,data,arrays,dev,held))} for name,spec in selections.items()]
        frame=pd.DataFrame(results)
        frame.to_csv(OUT/"cadence_reference_holdout.csv",index=False)
        print(frame.to_string(index=False))
        return
    strata=(data.domain+"/"+data.label).to_numpy()
    folds=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    scores,provenance=[],[]
    all_samplers=sum(bank.values(),[])
    for sampler in (*SAMPLERS,"select_inside_fold"):
        outputs=np.full((5,len(dev)),"",dtype="<U7")
        identity=np.full_like(outputs,"")
        pool=all_samplers if sampler=="select_inside_fold" else bank[sampler]
        for fold,(tr,va) in enumerate(folds):
            spec=choose(pool,data,arrays,dev[tr],42+fold)
            outputs[fold//5,va]=estimate(spec,data,arrays,dev[tr],dev[va])
            if sampler!="select_inside_fold":
                values=arrays[sampler,"tempo"]
                identity[fold//5,va]=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)).fit(
                    values[dev[tr]],data.domain.to_numpy()[dev[tr]]).predict(values[dev[va]])
        assert np.isin(outputs,["fail","success"]).all()
        scores.extend({"sampler":sampler,"repeat":i+1,**metrics(data,dev,row)} for i,row in enumerate(outputs))
        if sampler!="select_inside_fold":
            provenance.append({"sampler":sampler,"domain_balanced_accuracy":
                               np.mean([balanced_accuracy_score(data.domain.to_numpy()[dev],p) for p in identity])})
        print(sampler,"complete",flush=True)
    frame=pd.DataFrame(scores)
    frame.to_csv(OUT/"cadence_nested_repeats.csv",index=False)
    pd.DataFrame(provenance).to_csv(OUT/"cadence_domain_signal.csv",index=False)
    chosen={name:choose(specs,data,arrays,dev,42) for name,specs in bank.items()}
    chosen["select_inside_fold"]=choose(all_samplers,data,arrays,dev,42)
    frozen.write_text(json.dumps(chosen,indent=2),encoding="utf-8")
    print(frame.drop(columns="repeat").groupby("sampler").mean().to_string())


if __name__=="__main__":
    main()
