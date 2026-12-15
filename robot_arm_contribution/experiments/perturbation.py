"""Stress-test the predictions under small, compositional timing-feature drift."""
import json
import os
from pathlib import Path
from itertools import product

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from benchmark import metrics
from pair_ablation import build
from representations import SOURCE, TEMPO

OUT=Path(__file__).resolve().parent
PAIR=[TEMPO.index("motion_early_arm"),TEMPO.index("elapsed_middle_wrist")]


def jitter(matrix,rng,magnitude):
    original=matrix.reshape(-1,2,3,2)
    altered=original*np.exp(rng.normal(size=original.shape)*magnitude)
    total=altered.sum(axis=2,keepdims=True)
    corrected=3*altered/np.maximum(total,1e-12)
    return corrected.reshape(matrix.shape)


def main():
    source=SOURCE/"results/preprocessing"
    data=pd.concat([pd.read_csv(source/"features.csv"),pd.read_csv(source/"test_features.csv")],ignore_index=True)
    splits=pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    setting=json.loads((OUT/"pair_frozen.json").read_text(encoding="utf-8"))
    labels=data.label.to_numpy()
    sequence=data[TEMPO].to_numpy()
    assert np.allclose(sequence.reshape(-1,2,3,2).sum(axis=2),3)
    scores=[]
    for split in splits.itertuples():
        held=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train,test=np.flatnonzero(~held),np.flatnonzero(held)
        model_specs = {
            "tree":(DecisionTreeClassifier(max_depth=2,min_samples_leaf=5,random_state=42),list(range(12))),
            "pair_rbf":(build("pair_rbf",setting["pair_rbf|none"][0]),PAIR),
            "pair_qda":(build("pair_qda",setting["pair_qda|none"][0]),PAIR),
            "pair_hinge":(build("pair_hinge",setting["pair_hinge|none"][0]),PAIR),
        }
        baselines, fitted={},{}
        for name,(model,columns) in model_specs.items():
            fitted[name]=model.fit(sequence[np.ix_(train,columns)],labels[train])
            baselines[name]=fitted[name].predict(sequence[np.ix_(test,columns)])
        for magnitude, repeat in product((.02,.05,.10),range(15)):
            corrupted=jitter(sequence[test],np.random.default_rng(100_000+split.seed*100+repeat),magnitude)
            for name,(_,columns) in model_specs.items():
                result=fitted[name].predict(corrupted[:,columns])
                score=metrics(data,test,result)
                scores.append({"seed":split.seed,"repeat":repeat+1,"sigma":magnitude,"model":name,
                               "flip_rate":float(np.mean(result!=baselines[name])),
                               "accuracy_change":score["accuracy"]-np.mean(baselines[name]==labels[test]),
                               "accuracy":score["accuracy"]})
    frame=pd.DataFrame(scores)
    # Preserve per-split means to avoid treating simulated jitters as independent episodes.
    means=frame.groupby(["seed","sigma","model"],as_index=False).mean(numeric_only=True).drop(columns="repeat")
    means.to_csv(OUT/"input_perturbation.csv",index=False)
    print(means[means.seed.ne(42)].drop(columns="seed").groupby(["sigma","model"]).mean().round(4).to_string())


if __name__=="__main__":
    main()
