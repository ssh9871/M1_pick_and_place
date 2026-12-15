"""Compare pooled classification with domain specialists that infer no labels at test time."""
import argparse
import os
from pathlib import Path
import json
from itertools import product

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from benchmark import metrics
from representations import load

OUT=Path(__file__).resolve().parent


def fit_predict(spec,data,arrays,train,validation):
    strategy,view,method,c,source_mass=spec
    x=arrays[view]
    label=data.label.to_numpy()[train]
    source=data.domain.to_numpy()[train]
    y=(label=="success").astype(int)

    def estimate(xtr,ytr):
        steps=[StandardScaler()]
        if method=="logit_interaction":
            steps.extend([PolynomialFeatures(2,interaction_only=True,include_bias=False),StandardScaler()])
        if method=="lda":
            steps.append(LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=[.5,.5]))
        else:
            steps.append(LogisticRegression(C=c,class_weight="balanced",max_iter=800))
        return make_pipeline(*steps).fit(xtr,ytr)

    if strategy=="pooled":
        probability=estimate(x[train],y).predict_proba(x[validation])[:,1]
    else:
        estimates=[estimate(x[train[source==d]],y[source==d]).predict_proba(x[validation])[:,1]
                   for d in ("real","sim")]
        if strategy=="uniform":
            p_real=np.full(len(validation),.5)
        else:
            # Audit only: domain inferred from motion, without names, IDs or schema.
            detector=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=800))
            detector.fit(arrays["tempo"][train],(source=="real").astype(int))
            p_real=source_mass*detector.predict_proba(arrays["tempo"][validation])[:,1]+(1-source_mass)*.5
        probability=p_real*estimates[0]+(1-p_real)*estimates[1]
    return np.where(probability>=.5,"success","fail")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["development","holdout"])
    args=parser.parse_args()
    data,arrays=load()
    dev,held=np.arange(72),np.arange(72,91)
    strata=(data.domain+"/"+data.label).to_numpy()
    views=["tempo","tempo8","event","hypothesis2"]
    choices={strategy:list(product([strategy],views,["logit_interaction","lda"],[.3,3.],
                                   [.6,1.] if strategy=="soft_routed" else [0.]))
             for strategy in ("pooled","uniform","soft_routed")}
    for name,bank in choices.items():
        # Shrinkage LDA does not use c; compare it once for each view and routing strength.
        choices[name]=[spec for spec in bank if spec[2]!="lda" or spec[3]==.3]
    path=OUT/"experts_frozen.json"
    if args.mode=="holdout":
        frozen=json.loads(path.read_text(encoding="utf-8"))
        rows=[{"strategy":name,"configuration":str(config),
               **metrics(data,held,fit_predict(config,data,arrays,dev,held))}
              for name,config in frozen.items()]
        pd.DataFrame(rows).to_csv(OUT/"experts_reference_holdout.csv",index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        return

    def select(bank,train,seed):
        splits=list(StratifiedKFold(3,shuffle=True,random_state=seed).split(train,strata[train]))
        weighted=[]
        for configuration in bank:
            calculated=np.full(len(train),"",dtype="<U7")
            for tr,va in splits:
                calculated[va]=fit_predict(configuration,data,arrays,train[tr],train[va])
            val=metrics(data,train,calculated)
            weighted.append((val["domain_balanced"],val["accuracy"]))
        return bank[max(range(len(weighted)),key=weighted.__getitem__)]

    splits=list(RepeatedStratifiedKFold(n_splits=5,n_repeats=5,random_state=42).split(dev,strata[dev]))
    output=[]
    for name,bank in choices.items():
        results=np.full((5,len(dev)),"",dtype="<U7")
        for fold,(tr,va) in enumerate(splits):
            setting=select(bank,dev[tr],42+fold)
            results[fold//5,va]=fit_predict(setting,data,arrays,dev[tr],dev[va])
        assert np.isin(results,["fail","success"]).all()
        output.extend({"strategy":name,"repeat":i+1,**metrics(data,dev,guesses)}
                      for i,guesses in enumerate(results))
        print(name,"complete",flush=True)
    result=pd.DataFrame(output)
    result.to_csv(OUT/"experts_nested_repeats.csv",index=False)
    path.write_text(json.dumps({name:select(bank,dev,42) for name,bank in choices.items()},indent=2),encoding="utf-8")
    print(result.drop(columns="repeat").groupby("strategy").mean().to_string())


if __name__=="__main__":
    main()
