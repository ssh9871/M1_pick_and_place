"""Run an exploratory within-environment label permutation through nested pair selection.

The selection bank is part of the procedure being permuted. The fixed pair came
from earlier tree inspection and is intentionally absent from reported tests as
a separately chosen hypothesis. Only development episodes are loaded.
"""
import os
from pathlib import Path
from collections import Counter
import argparse
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from representations import SOURCE, TEMPO

OUT = Path(__file__).resolve().parent
EARLY = [i for i,c in enumerate(TEMPO) if "_early_" in c]
LATER = [i for i,c in enumerate(TEMPO) if "_early_" not in c]
PAIRS = [(i,j) for i in EARLY for j in LATER]


def pair_kernels(values, train, valid):
    scale = values[train].std(0)
    scale[scale <= 1e-10] = 1
    delta = ((values[:,None,:]-values[train][None,:,:])/scale)**2
    for first,second in PAIRS:
        kernel = np.exp(-.5*(delta[:,:,first]+delta[:,:,second]))
        yield kernel[train], kernel[valid]


def weighted_correct(truth,prediction,domain):
    return float(np.mean([np.mean(prediction[(domain==source)&(truth==label)]==label)
                          for source in (0,1) for label in (0,1)]))


def nested(values, labels, domain):
    strata = domain*2+labels
    cv = StratifiedKFold(5,shuffle=True,random_state=42)
    chosen = []
    prediction = np.full(len(labels),-1,np.int8)
    for fold,(train,valid) in enumerate(cv.split(values,strata)):
        inner=StratifiedKFold(3,shuffle=True,random_state=142+fold)
        guesses=np.full((len(PAIRS),len(train)),-1,np.int8)
        for sub_train,sub_valid in inner.split(values[train],strata[train]):
            for index,(k_train,k_valid) in enumerate(pair_kernels(values,train[sub_train],train[sub_valid])):
                guesses[index,sub_valid]=SVC(kernel="precomputed",C=1).fit(
                    k_train,labels[train[sub_train]]).predict(k_valid)
        scores=[(weighted_correct(labels[train],row,domain[train]),(labels[train]==row).mean()) for row in guesses]
        best=max(range(len(scores)),key=scores.__getitem__)
        k_train,k_valid=list(pair_kernels(values,train,valid))[best]
        prediction[valid]=SVC(kernel="precomputed",C=1).fit(k_train,labels[train]).predict(k_valid)
        chosen.append("|".join(TEMPO[i] for i in PAIRS[best]))
    assert (prediction>=0).all()
    return weighted_correct(labels,prediction,domain),float((labels==prediction).mean()),chosen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--runs",type=int,default=499)
    args=parser.parse_args()
    started=time.monotonic()
    frame=pd.read_csv(SOURCE/"results/preprocessing/features.csv")
    x=frame[TEMPO].to_numpy()
    y=frame.label.eq("success").to_numpy().astype(np.int8)
    domain=frame.domain.eq("sim").to_numpy().astype(np.int8)
    groups=[np.flatnonzero(domain==i) for i in range(2)]
    balanced,accuracy,chosen=nested(x,y,domain)
    print(f"Observed {balanced:.5f}; pair selections {Counter(chosen)}",flush=True)
    random=np.random.default_rng(20261211)
    rows=[{"iteration":0,"condition":"observed","domain_balanced":balanced,"accuracy":accuracy}]
    target=OUT/"pair_permutation.csv"
    for i in range(1,args.runs+1):
        permuted=y.copy()
        for group in groups:
            permuted[group]=random.permutation(y[group])
        result,acc,_=nested(x,permuted,domain)
        rows.append({"iteration":i,"condition":"shuffled_within_domain","domain_balanced":result,"accuracy":acc})
        if i%25==0 or i==args.runs:
            pd.DataFrame(rows).to_csv(target,index=False)
            print(f"Permutation {i}/{args.runs}; elapsed {time.monotonic()-started:.0f}s",flush=True)
    null=np.array([row["domain_balanced"] for row in rows[1:]])
    print(f"Null mean {null.mean():.4f}; 95th quantile {np.quantile(null,.95):.4f}; "
          f"exploratory permutation p={(1+(null>=balanced-1e-12).sum())/(1+len(null)):.4f}",flush=True)


if __name__=="__main__":
    main()
