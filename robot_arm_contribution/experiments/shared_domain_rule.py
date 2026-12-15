"""Compare pooled, shared-direction, and worst-domain training on CSV only."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO


def shared_features(inputs, truth, domain):
    effects = []
    for name in np.unique(domain):
        subset = domain == name
        labels = truth[subset]
        n = labels.sum()
        ranks = rankdata(inputs[subset], axis=0)
        effects.append((ranks[labels].sum(axis=0) - n*(n+1)/2) / (n*(len(labels)-n)) - .5)
    effects = np.array(effects)
    same = (effects > 0).all(axis=0) | (effects < 0).all(axis=0)
    strength = np.min(abs(effects), axis=0)
    return [i for i in np.argsort(-strength, kind="stable") if same[i] and strength[i] >= .05][:5]


def fit_worst_domain(train, y, domain):
    z = np.c_[train, np.ones(len(train))]
    sets = [domain == name for name in np.unique(domain)]
    weights = [np.where(y[part], .5 / y[part].sum(), .5 / (~y[part]).sum()) for part in sets]

    def objective(w):
        score = z @ w
        loss = np.logaddexp(0., score) - y*score
        residual = expit(score) - y
        per_domain = [weight @ loss[part] for part, weight in zip(sets, weights)]
        grad = np.array([(weight*residual[part]) @ z[part] for part, weight in zip(sets, weights)])
        ridge = .15
        magnitude = logsumexp(12*np.array(per_domain))/12 + .5*ridge*(w[:-1] @ w[:-1])
        gradient = softmax(12*np.array(per_domain)) @ grad + ridge*np.r_[w[:-1],0.]
        return magnitude, gradient

    fit = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    assert fit.success
    return fit.x


def worst_domain(train, y, domain, test):
    return expit(np.c_[test, np.ones(len(test))] @ fit_worst_domain(train, y, domain))


def evaluate(cases, features, train, test):
    y = cases.label.eq("success").to_numpy()
    domain = cases.domain.to_numpy()
    x = features.iloc[train]
    test_values = features.iloc[test]
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=42)
    tree.fit(x[TEMPO], y[train])
    yield "tree_10", tree.predict_proba(test_values[TEMPO])[:,1], ""
    for name, selected in (("contrast", ["speed_contrast"]), ("phase", list(features.columns[len(TEMPO)+1:])),
                           ("all", list(features.columns))):
        train_raw, test_raw = x[selected].to_numpy(), test_values[selected].to_numpy()
        scaler = StandardScaler().fit(train_raw)
        u, v = scaler.transform(train_raw).clip(-6,6), scaler.transform(test_raw).clip(-6,6)
        classifier = LogisticRegression(C=.25, max_iter=400).fit(u, y[train])
        yield f"{name}_pooled", classifier.predict_proba(v)[:,1], ""
        yield f"{name}_worst_domain", worst_domain(u, y[train], domain[train], v), ""
        if name == "all":
            indices = shared_features(u, y[train], domain[train])
            if indices:
                classifier = LogisticRegression(C=.25, max_iter=400).fit(u[:,indices], y[train])
                selected_prediction = classifier.predict_proba(v[:,indices])[:,1]
                selected_weighted = worst_domain(u[:,indices], y[train], domain[train], v[:,indices])
            else:
                selected_prediction = np.full(len(test), y[train].mean())
                selected_weighted = np.full(len(test), .5)
            names = ";".join(selected[i] for i in indices)
            yield "shared_direction_pooled", selected_prediction, names
            yield "shared_direction_worst_domain", selected_weighted, names


def main():
    root = SOURCE / "results/preprocessing"
    dev, ref = pd.read_csv(root/"features.csv"), pd.read_csv(root/"test_features.csv")
    data = pd.concat([dev, ref], ignore_index=True)
    phase = pd.read_csv(OUT/"phase_hypothesis_inputs_first_opening.csv").set_index("episode_key")
    tempo = data[TEMPO].copy()
    tempo["speed_contrast"] = tempo.motion_early_arm - tempo.elapsed_middle_wrist
    features = pd.concat([tempo, phase.loc[data.episode_key].reset_index(drop=True)], axis=1)
    assert features.columns.is_unique and np.isfinite(features).all().all()
    dev_indices, ref_indices = np.arange(len(dev)), np.arange(len(dev), len(data))
    scores, predictions = [], []

    def run(stage, repeat, train, test):
        assert not np.intersect1d(train, test).size
        for model, probability, selection in evaluate(data, features, train, test):
            predictions.extend(dict(stage=stage, repeat=repeat, row=index, model=model, p=p)
                               for index, p in zip(test, probability))
            if stage != "development":
                scores.append(dict(stage=stage, repeat=repeat, model=model, selection=selection,
                                   auc=roc_auc_score(data.label.iloc[test].eq("success"), probability),
                                   **metrics(data, test, np.where(probability>.5,"success","fail"))))

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=8, random_state=3616)
    for i, (train, test) in enumerate(outer.split(dev_indices, dev.domain + "/" + dev.label)):
        run("development", i//5, train, test)
    run("reference",42,dev_indices,ref_indices)
    for name in ("real","sim"):
        mask = data.domain.eq(name).to_numpy()
        run(f"{name}_to_other", 0, np.flatnonzero(mask), np.flatnonzero(~mask))
    history = pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    for split in history.itertuples():
        if split.seed != 42:
            mask = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            run("resplits",split.seed,np.flatnonzero(~mask),np.flatnonzero(mask))
    frame = pd.DataFrame(predictions)
    for (repeat, model), group in frame[frame.stage.eq("development")].groupby(["repeat","model"]):
        rows = group.row.to_numpy()
        assert len(rows)==len(dev) and len(np.unique(rows))==len(dev)
        scores.append(dict(stage="development", repeat=repeat, model=model,
                           auc=roc_auc_score(data.label.iloc[rows].eq("success"), group.p),
                           **metrics(data, rows,np.where(group.p>.5,"success","fail"))))
    result = pd.DataFrame(scores)
    result.to_csv(OUT/"shared_domain_rule_results.csv",index=False)
    print(result.groupby(["stage","model"])[["accuracy","domain_balanced","auc"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
