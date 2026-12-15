"""Stress-test the alternative candidates highlighted by the known holdout."""
import os
from pathlib import Path
import json

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from benchmark import Candidate, metrics, predict
from domain_robust import Setup, predict_robust, prepare, fit_selection
from pair_ablation import predict_pair, select
from representations import SOURCE, load

OUT = Path(__file__).resolve().parent
MODELS = ["tree_reference", "pair_rbf", "pair_hinge", "pair_qda",
          "contrast_projected_logistic", "contrast_weighted_logistic"]


def fit_and_predict(name, data, arrays, train, test, seed, allow_selection=True):
    if name == "tree_reference":
        return predict(Candidate("reference","tempo","tree"),data,arrays,train,test)
    if name.startswith("pair"):
        # Per-fold adjustment by development data only. If only one environment
        # is available, use the setting originally fixed on the mixed development.
        setting = (select(name,"none",data,arrays,train,seed) if allow_selection else
                   json.loads((OUT/"pair_frozen.json").read_text())[name+"|none"])
        return predict_pair(name,setting,data,arrays,train,test)
    kind = "remove_domain_direction" if name=="contrast_projected_logistic" else "equal_source_label"
    configs=[Setup("contrasts","logistic",c,kind) for c in (.1,1.,10.)]
    setting = fit_selection(configs,data,arrays,train,seed) if allow_selection else (
        Setup(**json.loads((OUT/"robust_frozen.json").read_text())[kind]))
    return predict_robust(setting,data,arrays,train,test)


def main():
    data, arrays = load()
    arrays = prepare(arrays)
    history=pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    groups=(data.domain+"/"+data.label).to_numpy()
    scores=[]
    for split in history.itertuples():
        test_mask=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train,test=np.flatnonzero(~test_mask),np.flatnonzero(test_mask)
        for name in MODELS:
            predicted=fit_and_predict(name,data,arrays,train,test,split.seed)
            scores.append({"seed":split.seed,"model":name,**metrics(data,test,predicted)})
        if split.seed%20==0:
            print(f"Robustness split {split.seed} complete",flush=True)
    resplits=pd.DataFrame(scores)
    resplits.to_csv(OUT/"alternative_stress_resplits.csv",index=False)
    print(resplits[resplits.seed.ne(42)].drop(columns="seed").groupby("model").mean().to_string(),flush=True)

    # More severe changes in data composition and fewer episodes per training fold.
    curve=[]
    focus=["tree_reference","pair_rbf","pair_qda","contrast_projected_logistic"]
    for split in history.iloc[:30].itertuples():
        test_mask=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train,test=np.flatnonzero(~test_mask),np.flatnonzero(test_mask)
        for size in (36,54,72):
            selected=train if size==72 else train_test_split(
                train,train_size=size,stratify=groups[train],random_state=100+split.seed)[0]
            for name in focus:
                pred=fit_and_predict(name,data,arrays,selected,test,split.seed)
                curve.append({"seed":split.seed,"training_size":size,"model":name,**metrics(data,test,pred)})
    pd.DataFrame(curve).to_csv(OUT/"alternative_learning_curve.csv",index=False)

    transfer=[]
    for domain in ("real","sim"):
        train=np.flatnonzero(data.domain.eq(domain))
        test=np.flatnonzero(data.domain.ne(domain))
        for name in focus:
            # Tune on the observed domain only. No mixed-development parameters enter.
            # For the two-feature candidates the identities are still retrospective.
            pred=fit_and_predict(name,data,arrays,train,test,42)
            transfer.append({"model":name,"train_domain":domain,"test_domain":data.domain.iloc[test[0]],
                             **metrics(data,test,pred)})
    pd.DataFrame(transfer).to_csv(OUT/"alternative_cross_domain.csv",index=False)


if __name__=="__main__":
    main()
