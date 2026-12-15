"""Separate movement-context modeling from reuse of the already-known tree feature pair."""
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from benchmark import Candidate, metrics, predict
from representations import TEMPO, load, SOURCE

OUT = Path(__file__).resolve().parent
EARLY = tuple(i for i, column in enumerate(TEMPO) if "_early_" in column)
FOLLOWING = tuple(i for i, column in enumerate(TEMPO) if "_early_" not in column)
PAIRS = list(product(EARLY, FOLLOWING))
CONTROLS = ["fixed_pair", "early_only", "following_only", "learned_pair",
            "rbf_all12", "additive_early_following", "joint_early_following",
            "blend_tempo_event", "blend_tempo_trajectory", "tree_reference"]


def movement_kernel(training, validation):
    scaler = StandardScaler().fit(training)
    x, y = scaler.transform(training), scaler.transform(validation)
    xx, yx = cdist(x, x, "sqeuclidean"), cdist(y, x, "sqeuclidean")
    nonzero = xx[xx > 1e-12]
    scale = np.median(nonzero) if len(nonzero) else 1.
    return np.exp(-xx/scale), np.exp(-yx/scale)


def guess(name, setting, data, arrays, tr, va):
    if name == "tree_reference":
        return predict(Candidate("reference", "tempo", "tree"), data, arrays, tr, va)
    labels = data.label.to_numpy()[tr]
    x = arrays["tempo"]
    if name in ["fixed_pair", "early_only", "following_only", "learned_pair", "rbf_all12"]:
        c, columns = setting
        return make_pipeline(StandardScaler(), SVC(C=c, gamma="scale")).fit(
            x[np.ix_(tr, columns)], labels).predict(x[np.ix_(va, columns)])
    c, weight = setting
    if name in ["additive_early_following", "joint_early_following"]:
        a = movement_kernel(x[np.ix_(tr, EARLY)], x[np.ix_(va, EARLY)])
        b = movement_kernel(x[np.ix_(tr, FOLLOWING)], x[np.ix_(va, FOLLOWING)])
    else:
        a = movement_kernel(x[tr], x[va])
        view = "event" if name == "blend_tempo_event" else "active_speed_conv"
        b = movement_kernel(arrays[view][tr], arrays[view][va])
    kernels = [left*right if name == "joint_early_following" else
               ((1-weight)*left + weight*right) for left, right in zip(a, b)]
    return SVC(C=c, kernel="precomputed").fit(kernels[0], labels).predict(kernels[1])


def settings(name):
    scale = [.1, 1., 10.]
    if name == "tree_reference":
        return [None]
    if name == "learned_pair":
        return list(product([1.], PAIRS))
    selectors = {"fixed_pair": tuple(TEMPO.index(column) for column in
                    ("motion_early_arm", "elapsed_middle_wrist")), "early_only": EARLY,
                 "following_only": FOLLOWING, "rbf_all12": tuple(range(len(TEMPO)))}
    if name in selectors:
        return [(c, selectors[name]) for c in scale]
    weights = [.25, .5, .75] if name.startswith("blend") else [.5]
    return list(product(scale, weights))


def select(name, data, arrays, indices, seed, folds=4):
    choices = settings(name)
    if len(choices) == 1:
        return choices[0]
    strata = (data.domain + "/" + data.label).to_numpy()[indices]
    inner = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(indices, strata))
    scores = []
    for setting in choices:
        predicted = np.full(len(indices), "", dtype="<U7")
        for tr, va in inner:
            predicted[va] = guess(name, setting, data, arrays, indices[tr], indices[va])
        assert np.isin(predicted, ["fail", "success"]).all()
        score = metrics(data, indices, predicted)
        scores.append((score["domain_balanced"], score["accuracy"]))
    return choices[max(range(len(choices)), key=scores.__getitem__)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "holdout", "resplit"])
    args = parser.parse_args()
    data, arrays = load()
    dev, held = np.arange(72), np.arange(72, 91)
    strata = (data.domain + "/" + data.label).to_numpy()
    path = OUT / "controls_frozen.json"
    if args.mode == "holdout":
        frozen = json.loads(path.read_text(encoding="utf-8"))
        evaluated = []
        for name, setting in frozen["settings"].items():
            prediction = guess(name, setting, data, arrays, dev, held)
            evaluated.append({"model":name, **metrics(data, held, prediction)})
        summary = pd.DataFrame(evaluated)
        summary.to_csv(OUT / "controls_reference_holdout.csv", index=False)
        print(summary.to_string(index=False))
        return
    if args.mode == "resplit":
        frozen = json.loads(path.read_text(encoding="utf-8"))
        methods = [frozen["winner"], "fixed_pair", "learned_pair", "rbf_all12", "tree_reference"]
        methods = list(dict.fromkeys(methods))
        splits = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
        rows = []
        for split in splits.itertuples():
            is_test = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
            assert (len(train),len(test)) == (72,19)
            for name in methods:
                setting = select(name, data, arrays, train, split.seed, folds=3)
                prediction = guess(name, setting, data, arrays, train, test)
                rows.append({"seed": split.seed, "model": name, **metrics(data,test,prediction)})
            if split.seed%20 == 0:
                print(f"Historical split {split.seed} complete", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "controls_resplits.csv", index=False)
        print(frame[frame.seed.ne(42)].drop(columns="seed").groupby("model").mean().to_string())
        return

    outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42).split(dev, strata[dev]))
    scores, choices = [], []
    for name in CONTROLS:
        output = np.full((5,len(dev)), "", dtype="<U7")
        for fold, (train, test) in enumerate(outer):
            setting = select(name, data, arrays, dev[train], seed=142+fold)
            output[fold//5, test] = guess(name, setting, data, arrays, dev[train], dev[test])
            choices.append({"model": name, "fold": fold+1, "setting": str(setting)})
        assert np.isin(output, ["fail","success"]).all()
        scores.extend({"model":name,"repeat":i+1,**metrics(data,dev,prediction)} for i,prediction in enumerate(output))
        print(name, "completed", flush=True)
    results = pd.DataFrame(scores)
    results.to_csv(OUT / "controls_nested_repeats.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "controls_nested_choices.csv", index=False)
    mean = results.drop(columns="repeat").groupby("model").mean().sort_values("domain_balanced", ascending=False)
    mean.to_csv(OUT / "controls_nested_summary.csv")
    selected = {name: select(name, data, arrays, dev, seed=42) for name in CONTROLS}
    winner = mean.drop(index=["tree_reference","fixed_pair"]).index[0]
    path.write_text(json.dumps({"winner":winner,"settings":selected}, indent=2), encoding="utf-8")
    print(mean.to_string())

    # A high provenance classification score means these inputs still encode environment.
    diagnostic = []
    for view in ("tempo","hypothesis2","tempo8","event","phase_path","active_speed_conv"):
        predictions = np.full((5,len(dev)), "", dtype="<U7")
        for fold,(train,test) in enumerate(outer):
            model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
            model.fit(arrays[view][dev[train]],data.domain.to_numpy()[dev[train]])
            predictions[fold//5,test] = model.predict(arrays[view][dev[test]])
        diagnostic.append({"view":view,"domain_prediction_balanced_accuracy":
                           np.mean([balanced_accuracy_score(data.domain.to_numpy()[dev],y) for y in predictions])})
    pd.DataFrame(diagnostic).to_csv(OUT / "domain_signal.csv",index=False)


if __name__ == "__main__":
    main()
