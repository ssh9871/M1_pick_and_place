"""Classify using how measured movement follows commands across grasp and release."""
import argparse
import json
import os
import sys
from itertools import product
from pathlib import Path

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from benchmark import metrics
from representations import SOURCE, TEMPO, interpolate

OUT=Path(__file__).resolve().parent
GROUPS=(slice(0,3),slice(3,4),slice(4,7),slice(7,11))


def tracking_features(pre,row):
    domain,side=row[pre.DOMAIN],row[pre.ACTIVE]
    path=pre.episode_path(row)
    frame=pre.read_episode(path,domain)
    raw=pd.read_csv(path)
    group=pre.GROUPS[side]
    columns=group["arm"]+group["hand"]
    inverse={value:key for key,value in pre.REAL_TO_SIM.items()}
    joints=[column.removeprefix(pre.OBSERVATION) for column in columns]
    if domain=="real":
        joints=[inverse[joint] for joint in joints]
    command=raw[["action."+joint for joint in joints]].to_numpy()
    observed=frame[columns].to_numpy()
    time=frame.timestamp.to_numpy()
    grasp=time[int(row[pre.GRASP])]
    release=time[0]+row["placement_time"]
    # Differences in static offsets across recorders are less informative than
    # residual changes relative to an episode's own start and motion range.
    measured=observed-observed[0]
    cmd=command-command[0]
    amplitude=np.maximum(np.maximum(np.ptp(measured,axis=0),np.ptp(cmd,axis=0)),.10)
    grid=np.linspace(time[0],time[-1],max(8,round((time[-1]-time[0])*10)+1))
    measured=interpolate(time,measured,grid)/amplitude
    nominal=interpolate(time,cmd,grid)/amplitude
    eval_lags=np.array([-.2,-.1,0,.1,.2])
    guesses=np.stack([interpolate(time,cmd,np.clip(grid-delay,time[0],time[-1]))/amplitude
                     for delay in eval_lags])
    carry=(grid>=grasp)&(grid<=release)
    if not carry.any():
        carry=np.ones(len(grid),bool)
    lag_error=np.mean(np.abs(guesses[:,carry,:7]-measured[carry,:7]),axis=(1,2))
    aligned=guesses[np.argmin(lag_error)]
    zero, lagged = np.abs(measured-nominal), np.abs(measured-aligned)
    release_window=np.abs(grid-release)<=.40
    prev_window=(grid>=release-1.2)&(grid<release-.4)
    grasp_window=np.abs(grid-grasp)<=.40
    context=[grasp_window,carry,release_window,prev_window]
    raw_features, contrast, kinetic = [],[],[]
    for residual in (zero, lagged):
        for s in GROUPS:
            avg=np.array([residual[where,s].mean() if where.any() else 0. for where in context])
            raw_features.extend(avg)
            reference=float(np.median(residual[:,s]))
            ratios=(avg-reference)/max(reference,.025)
            contrast.extend(ratios.clip(-5,5))
            contrast.extend([(avg[2]-avg[3])/max(avg[2]+avg[3],.025),
                             (avg[0]-avg[1])/max(avg[0]+avg[1],.025)])
    for s in GROUPS:
        velocities=np.abs(np.diff(measured[:,s],axis=0))
        orders=np.abs(np.diff(nominal[:,s],axis=0))
        error=np.abs(velocities-orders)
        scale=max(float(error.mean()),.002)
        for mask in (grasp_window,carry,release_window):
            kinetic.append(float(error[mask[1:]].mean()/scale) if mask[1:].any() else 0.)
    return {"residual":np.array(raw_features), "residual_contrast":np.array(contrast),
            "kinetic_following":np.array(kinetic)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    sys.path.insert(0,str(SOURCE))
    import preprocess as pre
    root=SOURCE/"results/preprocessing"
    data=pd.concat([pd.read_csv(root/"features.csv"),pd.read_csv(root/"test_features.csv")],ignore_index=True)
    samples=[tracking_features(pre,row) for row in data.to_dict("records")]
    arrays={name:np.stack([row[name] for row in samples]) for name in samples[0]}
    arrays["tempo"]=data[TEMPO].to_numpy()
    arrays["joined"]=np.column_stack([arrays["tempo"],arrays["residual_contrast"]])
    assert all(np.isfinite(array).all() for array in arrays.values())
    dev,held=np.arange(72),np.arange(72,91)
    strata=(data.domain+"/"+data.label).to_numpy()
    labels=data.label.to_numpy()
    candidates={name:list(product([name],["logistic","rbf"],[.1,1.,10.])) for name in arrays}

    def fit(spec,tr,va):
        view,method,c=spec
        x=arrays[view]
        classifier=SVC(C=c,gamma="scale") if method=="rbf" else LogisticRegression(C=c,max_iter=1000)
        return make_pipeline(RobustScaler(),classifier).fit(x[tr],labels[tr]).predict(x[va])

    def select(bank,indices,seed):
        inner=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(indices,strata[indices]))
        values=[]
        for spec in bank:
            out=np.full(len(indices),"",dtype="<U7")
            for tr,va in inner:
                out[va]=fit(spec,indices[tr],indices[va])
            score=metrics(data,indices,out)
            values.append((score["domain_balanced"],score["accuracy"]))
        return bank[max(range(len(values)),key=values.__getitem__)]

    path=OUT/"tracking_frozen.json"
    if args.mode=="holdout":
        selected=json.loads(path.read_text(encoding="utf-8"))
        out=pd.DataFrame([{"view":name,"setting":str(spec),**metrics(data,held,fit(spec,dev,held))}
                          for name,spec in selected.items()])
        out.to_csv(OUT/"tracking_reference_holdout.csv",index=False)
        print(out.to_string(index=False))
        return
    rows, provenance=[],[]
    outer=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    for name,bank in candidates.items():
        guesses=np.full((5,len(dev)),"",dtype="<U7")
        sources=np.full_like(guesses,"")
        for fold,(tr,va) in enumerate(outer):
            spec=select(bank,dev[tr],42+fold)
            guesses[fold//5,va]=fit(spec,dev[tr],dev[va])
            model=make_pipeline(RobustScaler(),LogisticRegression(C=.1,max_iter=1000))
            model.fit(arrays[name][dev[tr]],data.domain.to_numpy()[dev[tr]])
            sources[fold//5,va]=model.predict(arrays[name][dev[va]])
        rows.extend({"view":name,"repeat":i+1,**metrics(data,dev,row)} for i,row in enumerate(guesses))
        provenance.append({"view":name,"domain_balanced_accuracy":np.mean([
            balanced_accuracy_score(data.domain.to_numpy()[dev],row) for row in sources])})
        print(name,"complete",flush=True)
    for name,dataframe in (("tracking_nested_repeats",pd.DataFrame(rows)),
                           ("tracking_domain_signal",pd.DataFrame(provenance))):
        dataframe.to_csv(OUT/f"{name}.csv",index=False)
    path.write_text(json.dumps({name:select(bank,dev,42) for name,bank in candidates.items()},indent=2),encoding="utf-8")
    print(pd.DataFrame(rows).drop(columns="repeat").groupby("view").mean().to_string())


if __name__=="__main__":
    main()
