"""Compare the effect of adding sim and real data to the same evaluation cases."""
import os
from pathlib import Path
import json

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import balanced_accuracy_score
from pair_ablation import build
from representations import SOURCE, TEMPO

OUT=Path(__file__).resolve().parent
PAIR=["motion_early_arm","elapsed_middle_wrist"]


def main():
    root=SOURCE/"results/preprocessing"
    data=pd.concat([pd.read_csv(root/"features.csv"),pd.read_csv(root/"test_features.csv")],ignore_index=True)
    history=pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    frozen=json.loads((OUT/"pair_frozen.json").read_text(encoding="utf-8"))
    truth=data.label.to_numpy()
    domain=data.domain.to_numpy()
    strata=(data.domain+"/"+data.label).to_numpy()
    specs={
        "tree":(TEMPO,lambda:DecisionTreeClassifier(max_depth=2,min_samples_leaf=5,random_state=42)),
        "pair_rbf":(PAIR,lambda:build("pair_rbf",frozen["pair_rbf|none"][0])),
        "pair_qda":(PAIR,lambda:build("pair_qda",frozen["pair_qda|none"][0])),
    }
    rows=[]
    for split in history.itertuples():
        mask=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        pool,test=np.flatnonzero(~mask),np.flatnonzero(mask)
        real=pool[domain[pool]=="real"]
        sim=pool[domain[pool]=="sim"]
        # Same-size controls help separate diversity from the effect of extra examples.
        mixed34=train_test_split(pool,train_size=34,stratify=strata[pool],random_state=2000+split.seed)[0]
        mixed38=train_test_split(pool,train_size=38,stratify=strata[pool],random_state=3000+split.seed)[0]
        for scope,train in {"real38":real,"sim34":sim,"mixed34":mixed34,
                            "mixed38":mixed38,"mixed72":pool}.items():
            for model,(columns,builder) in specs.items():
                x=data[columns].to_numpy()
                algorithm=builder().fit(x[train],truth[train])
                predicted=algorithm.predict(x[test])
                for target in ("real","sim"):
                    group=domain[test]==target
                    y=truth[test][group]
                    guess=predicted[group]
                    rows.append({"seed":split.seed,"model":model,"train":scope,"target":target,
                                 "accuracy":float((y==guess).mean()),
                                 "balanced":balanced_accuracy_score(y,guess)})
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"source_addition.csv",index=False)
    print(frame[frame.seed.ne(42)].drop(columns="seed").groupby(["model","train","target"]).mean().round(4).to_string())


if __name__=="__main__":
    main()
