"""Choose non-tree models on 72 development episodes, then score the known holdout."""
import argparse
import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectPercentile, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, SplineTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from representations import SOURCE, load

OUT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Candidate:
    family: str
    view: str
    method: str
    c: float = 1.
    transform: str = "none"
    balanced_domains: bool = False

    @property
    def name(self):
        return "|".join(map(str, asdict(self).values()))


def candidates():
    bank = []
    for view in ["tempo", "tempo8", "hypothesis2", "event", "tempo_event", "phase_path", "event_windows"]:
        for c in [.01, .1, 1.]:
            bank.append(Candidate("linear", view, "logistic", c))
        for c in [.1, 1., 10.]:
            bank.append(Candidate("rbf", view, "rbf", c))
        if view in ("tempo", "tempo8", "event", "phase_path"):
            bank.append(Candidate("linear", view, "lda"))
            bank.append(Candidate("rbf", view, "rbf", 3., "robust"))
    for view in ["tempo", "tempo8", "hypothesis2", "event", "tempo_event"]:
        for c in [.03, .3, 3.]:
            bank.append(Candidate("interaction", view, "logistic", c, "products"))
            if view in ["hypothesis2", "tempo8"]:
                bank.append(Candidate("interaction", view, "logistic", c, "hinges"))
        bank.append(Candidate("interaction", view, "logistic", .3, "additive"))
        if view in ["tempo", "tempo_event", "hypothesis2"]:
            bank.append(Candidate("interaction", view, "logistic", .3, "products", True))
    for view in ["sequence_flat", "active_flat", "aligned_flat", "release_window_flat", "active_speed_flat"]:
        for c in [.1, 1.]:
            bank.append(Candidate("ordered_trajectory", view, "logistic", c, "pca8"))
            bank.append(Candidate("ordered_trajectory", view, "rbf", c, "pca8"))
    for view in ["sequence_conv", "active_conv", "aligned_conv", "release_window_conv", "active_speed_conv"]:
        for c in [.03, .3, 3.]:
            bank.append(Candidate("random_conv", view, "logistic", c))
        bank.append(Candidate("random_conv", view, "logistic", .3, "select"))
    for view in ["dtw_active", "dtw_aligned", "dtw_speed"]:
        for k in [1, 3, 5, 7]:
            bank.append(Candidate("dtw", view, "neighbors", k))
    return bank


def make_model(spec):
    if spec.method == "tree":
        return DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=42)
    if spec.method == "neighbors":
        return KNeighborsClassifier(n_neighbors=int(spec.c), metric="precomputed", weights="distance")
    steps = [RobustScaler() if spec.transform == "robust" else StandardScaler()]
    if spec.transform == "products":
        steps += [PolynomialFeatures(degree=2, interaction_only=True, include_bias=False), StandardScaler()]
    if spec.transform in ("additive", "hinges"):
        steps += [SplineTransformer(n_knots=3, degree=1, include_bias=False)]
        if spec.transform == "hinges":
            # Tensor products of piecewise bases implement smooth conditional effects.
            steps += [PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)]
        steps += [StandardScaler()]
    if spec.transform == "pca8":
        steps += [PCA(n_components=8, svd_solver="full")]
    if spec.transform == "select":
        steps += [SelectPercentile(f_classif, percentile=10)]
    if spec.method == "logistic":
        steps += [LogisticRegression(C=spec.c, max_iter=600)]
    elif spec.method == "rbf":
        steps += [SVC(C=spec.c, gamma="scale")]
    elif spec.method == "lda":
        steps += [LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")]
    return make_pipeline(*steps)


def predict(spec, data, arrays, train, test):
    values = arrays[spec.view]
    if spec.method == "neighbors":
        x, y = values[np.ix_(train, train)], values[np.ix_(test, train)]
    else:
        x, y = values[train], values[test]
    actual = data.label.to_numpy()[train]
    model = make_model(spec)
    kwargs = {}
    if spec.balanced_domains:
        groups = (data.domain + "/" + data.label).to_numpy()[train]
        _, inverse, count = np.unique(groups, return_inverse=True, return_counts=True)
        kwargs["logisticregression__sample_weight"] = len(train) / (len(count) * count[inverse])
    return model.fit(x, actual, **kwargs).predict(y)


def metrics(data, indices, predicted):
    actual = data.label.to_numpy()[indices]
    domains = data.domain.to_numpy()[indices]
    scores = {"accuracy": (actual == predicted).mean(),
              "balanced": balanced_accuracy_score(actual, predicted)}
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=["fail", "success"]).ravel()
    scores.update(fail_correct=int(tn), fail_incorrect=int(fp), success_incorrect=int(fn), success_correct=int(tp),
                  fail_recall=tn / (tn+fp), success_recall=tp / (tp+fn))
    for domain in sorted(set(domains)):
        subset = domains == domain
        scores[domain+"_balanced"] = balanced_accuracy_score(actual[subset], predicted[subset])
        scores[domain+"_correct"] = int((actual[subset] == predicted[subset]).sum())
    scores["domain_balanced"] = np.mean([scores[d+"_balanced"] for d in set(domains)])
    return scores


def rank(bank, data, arrays, indices, n_splits, n_repeats, seed):
    strata = (data.domain + "/" + data.label).to_numpy()[indices]
    splits = list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
                  .split(indices, strata))
    rows = []
    for spec in bank:
        predictions = np.full((n_repeats, len(indices)), "", dtype="<U7")
        for fold, (tr, va) in enumerate(splits):
            predictions[fold//n_splits, va] = predict(spec, data, arrays, indices[tr], indices[va])
        assert np.isin(predictions, ["fail", "success"]).all()
        for repeat, row in enumerate(predictions, 1):
            rows.append({"candidate": spec.name, "family": spec.family, "repeat": repeat,
                         **metrics(data, indices, row)})
    details = pd.DataFrame(rows)
    ranking = details.groupby(["family", "candidate"], as_index=False).mean(numeric_only=True)
    ranking = ranking.sort_values(["domain_balanced", "accuracy"], ascending=False, kind="stable")
    return ranking, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["development", "holdout"])
    args = parser.parse_args()
    data, arrays = load(SOURCE)
    development, test = np.arange(72), np.arange(72, 91)
    bank = candidates()
    by_name = {candidate.name: candidate for candidate in bank}
    tree = Candidate("tree_reference", "tempo", "tree")
    strata = (data.domain + "/" + data.label).to_numpy()
    if args.mode == "holdout":
        frozen = json.loads((OUT / "frozen_choices.json").read_text(encoding="utf-8"))
        assert frozen["development_keys"] == data.iloc[development].episode_key.tolist()
        rows, cases = [], []
        for name in [frozen["winner"], *frozen["family_winners"], tree.name]:
            spec = tree if name == tree.name else by_name[name]
            if any(row["candidate"] == name for row in rows):
                continue
            prediction = predict(spec, data, arrays, development, test)
            rows.append({"candidate": name, "family": spec.family, **metrics(data, test, prediction)})
            for idx, guess in zip(test, prediction):
                episode = data.iloc[idx]
                cases.append({"candidate": name, "episode_key": episode.episode_key,
                              "label": episode.label, "prediction": guess})
        pd.DataFrame(rows).to_csv(OUT / "reference_holdout.csv", index=False)
        pd.DataFrame(cases).to_csv(OUT / "reference_predictions.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        return

    ranking, details = rank(bank + [tree], data, arrays, development, 5, 3, 42)
    ranking.to_csv(OUT / "development_screening.csv", index=False)
    details.to_csv(OUT / "development_repeats.csv", index=False)
    print(ranking[["family", "candidate", "accuracy", "domain_balanced"]].head(12).to_string(index=False), flush=True)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    families = sorted({spec.family for spec in bank}) + ["all_non_tree", "tree_reference"]
    nested_predictions = {name: np.full((3, len(development)), "", dtype="<U7") for name in families}
    selected = []
    for fold, (tr, va) in enumerate(outer.split(development, strata[development])):
        train, test_in_dev = development[tr], development[va]
        # Repeated inner validation reduces the impact of a single split in a small training fold.
        inner, _ = rank(bank, data, arrays, train, 3, 2, 142 + fold)
        for family in families:
            if family == "tree_reference":
                spec = tree
            else:
                candidate = inner.iloc[0] if family == "all_non_tree" else inner[inner.family.eq(family)].iloc[0]
                spec = by_name[candidate.candidate]
            nested_predictions[family][fold//5, va] = predict(spec, data, arrays, train, test_in_dev)
            selected.append({"fold": fold+1, "family": family, "selected": spec.name})
        print(f"Nested fold {fold+1}/15", flush=True)
    result, cases = [], []
    for family, predictions in nested_predictions.items():
        assert np.isin(predictions, ["fail", "success"]).all()
        for repeat, predicted in enumerate(predictions, 1):
            result.append({"family": family, "repeat": repeat, **metrics(data, development, predicted)})
            for idx, guess in zip(development, predicted):
                episode = data.iloc[idx]
                cases.append({"family": family, "repeat": repeat, "episode_key": episode.episode_key,
                              "label": episode.label, "prediction": guess})
    pd.DataFrame(result).to_csv(OUT / "nested_repeats.csv", index=False)
    pd.DataFrame(cases).to_csv(OUT / "nested_predictions.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "nested_choices.csv", index=False)
    nested_summary = pd.DataFrame(result).drop(columns="repeat").groupby("family").mean().sort_values(
        "domain_balanced", ascending=False)
    nested_summary.to_csv(OUT / "nested_summary.csv")
    print(nested_summary.round(4).to_string(), flush=True)
    eligible = nested_summary.drop(index=["tree_reference", "all_non_tree"])
    family_winners = ranking[ranking.family.ne("tree_reference")].drop_duplicates("family").set_index("family")
    winner = family_winners.loc[eligible.index[0], "candidate"]
    frozen = {"winner": winner, "family_winners": family_winners.candidate.tolist(),
              "development_keys": data.iloc[development].episode_key.tolist(), "candidate_count": len(bank),
              "rule": "Best family by nested domain-balanced accuracy, then its top development candidate."}
    (OUT / "frozen_choices.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
