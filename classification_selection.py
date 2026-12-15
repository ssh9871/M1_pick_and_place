"""Select a classifier with episode-level validation on development data only."""

import pickle
from math import comb

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from augmentation_experiment import build_augmentation, training_rows
from classify import CV_SPLITS, FINAL_MODEL, metrics, strata
from preprocess import (CLASSIFICATION_FEATURES, CLASSIFICATION_RESULTS, DOMAIN, KEY, LABEL,
                        LABELS, META, PLACEMENT_FEATURES, PREPROCESSING_RESULTS, QUALITY_COLUMNS,
                        RELEASE_WINDOW_FEATURES, SEED, episode_quality)


def candidates(originals):
    elapsed = originals.filter(regex="^elapsed_").columns.tolist()
    tempo = elapsed + originals.filter(regex=r"^motion_(early|middle|late)_").columns.tolist()
    release = originals.filter(
        regex=r"^release_.*_(acceleration|braking|opening_overlap|relative_speed)$"
              r"|^release_opening_speed$|^recovery_"
    ).columns.tolist()
    joints = originals.filter(regex=r"_(grasp_displacement|absolute_speed)$").columns.tolist()
    shape = originals.filter(regex=r"_(range|std)$").columns.tolist()
    all_features = originals.columns.difference(META + QUALITY_COLUMNS).tolist()
    choices = {}

    def add(name, columns, estimator, *transforms, conditions=("original",)):
        assert columns and len(columns) == len(set(columns))
        assert not set(columns).intersection(META + QUALITY_COLUMNS)
        for condition in conditions:
            choices[name + "/" + condition] = (
                columns, make_pipeline(VarianceThreshold(1e-12), *transforms, estimator), condition,
            )

    augmentation = ("original", "duplicate", "augmented")
    for c, gamma in ((.3, "scale"), (1, "scale"), (10, .01), (3, .1)):
        add(f"whole_pca8_rbf_{c}_{gamma}", CLASSIFICATION_FEATURES, SVC(C=c, gamma=gamma),
            StandardScaler(), PCA(8, svd_solver="full"))
    for c, gamma in ((1, "scale"), (3, .1)):
        for scaler in (StandardScaler(), RobustScaler()):
            add(f"elapsed_{scaler.__class__.__name__}_rbf_{c}", elapsed, SVC(C=c, gamma=gamma),
                scaler, conditions=augmentation if c == 3 and isinstance(scaler, RobustScaler)
                else ("original",))
    for depth in (1, 2, 3):
        for name, columns in (("elapsed", elapsed), ("tempo", tempo)):
            add(f"{name}_tree_{depth}", columns,
                DecisionTreeClassifier(max_depth=depth, min_samples_leaf=5, random_state=SEED),
                conditions=augmentation if name == "tempo" and depth == 2 else ("original",))
    add("tempo_release_rbf", tempo + release, SVC(C=3, gamma=.1), StandardScaler())
    add("release7_rbf", PLACEMENT_FEATURES + RELEASE_WINDOW_FEATURES, SVC(C=3, gamma=.1),
        StandardScaler())
    add("events_logistic", release + joints + ["carry_grip_variation", "carry_motion_fraction"],
        LogisticRegression(C=.03, max_iter=1000), StandardScaler(), conditions=augmentation)
    for k in (3, 7):
        add(f"release_joints_knn_{k}", joints, KNeighborsClassifier(k, weights="distance"),
            StandardScaler())
    for c, gamma in ((.3, "scale"), (10, .01)):
        add(f"shape_anova_rbf_{c}", shape, SVC(C=c, gamma=gamma), StandardScaler(),
            SelectPercentile(f_classif, percentile=25))
    add("shape_logistic", shape, LogisticRegression(C=.03, max_iter=1000), RobustScaler())
    for name, estimator in (("knn", KNeighborsClassifier(7, weights="distance")),
                            ("rbf", SVC(C=3)), ("logistic", LogisticRegression(C=.03, max_iter=1000))):
        add(f"combined_pca8_{name}", all_features, estimator, StandardScaler(), PCA(8, svd_solver="full"))
    return choices


def fit_candidate(candidate, train, augmentation):
    columns, estimator, condition = candidate
    prepared = training_rows(train, condition, augmentation)
    model = clone(estimator).fit(prepared[columns].to_numpy(), prepared[LABEL])
    return model, len(prepared) - len(train)


def split_scores(originals, predicted):
    actual = originals[[DOMAIN, LABEL]].assign(prediction=predicted)
    overall = metrics(actual)
    domain_scores = [metrics(group)["balanced_accuracy"] for _, group in actual.groupby(DOMAIN)]
    return {**overall, "domain_balanced_accuracy": np.mean(domain_scores)}


def compare(originals, choices, augmentation, *, splits, repeats, seed):
    splitter = RepeatedStratifiedKFold(n_splits=splits, n_repeats=repeats, random_state=seed)
    predictions = {name: np.full((repeats, len(originals)), "", dtype="<U7") for name in choices}
    counts = {name: [] for name in choices}
    for fold, (tr, va) in enumerate(splitter.split(originals, strata(originals))):
        train, valid = originals.iloc[tr], originals.iloc[va]
        assert set(train[KEY]).isdisjoint(valid[KEY])
        for name, candidate in choices.items():
            columns, _, _ = candidate
            model, added = fit_candidate(candidate, train, augmentation)
            predictions[name][fold // splits, va] = model.predict(valid[columns].to_numpy())
            counts[name].append(added)
    rows = []
    for name, predicted in predictions.items():
        assert np.isin(predicted, LABELS).all()
        scores = pd.DataFrame([split_scores(originals, values) for values in predicted])
        rows.append({"candidate": name, "n_features": len(choices[name][0]), **scores.mean().to_dict(),
                     "accuracy_sd": scores["accuracy"].std(ddof=0),
                     "mean_added_rows": np.mean(counts[name])})
    return pd.DataFrame(rows).sort_values(
        ["domain_balanced_accuracy", "accuracy", "mean_added_rows", "n_features", "candidate"],
        ascending=[False, False, True, True, True],
    )


def phase_of(column):
    if column.startswith(("elapsed_early_", "motion_early_", "before_grasp")):
        return "early"
    if column.startswith(("elapsed_middle_", "motion_middle_", "carry", "grasp")):
        return "middle"
    if column.startswith(("elapsed_late_", "motion_late_", "after_release", "post_release", "recovery")):
        return "late"
    if "release" in column or "opening" in column:
        return "release"
    return "whole"


def success_score(model, values):
    assert list(model.classes_) == LABELS
    if hasattr(model, "decision_function"):
        return model.decision_function(values)
    return 2 * model.predict_proba(values)[:, 1] - 1


def predict_selected(saved, episodes):
    columns, model = saved["columns"], saved["estimator"]
    values = episodes[columns].to_numpy()
    return episodes[META].assign(prediction=model.predict(values),
                                 decision_score=success_score(model, values), converged=True)


def explain_selected(saved, episodes):
    columns, model, reference = saved["columns"], saved["estimator"], saved["reference"]
    groups = {phase: [i for i, col in enumerate(columns) if phase_of(col) == phase]
              for phase in dict.fromkeys(map(phase_of, columns))}
    values = episodes[columns].to_numpy()
    n_groups = len(groups)
    masks = np.arange(1 << n_groups)
    hybrids = np.broadcast_to(reference, (len(values), len(masks), len(columns))).copy()
    for i, group in enumerate(groups.values()):
        hybrids[:, (masks & (1 << i)) != 0, :] = np.where(
            np.isin(np.arange(len(columns)), group), values[:, None, :],
            hybrids[:, (masks & (1 << i)) != 0, :],
        )
    scores = success_score(model, hybrids.reshape(-1, len(columns))).reshape(len(values), -1)
    contributions = {}
    for i, phase in enumerate(groups):
        flag = 1 << i
        subsets = masks[(masks & flag) == 0]
        weights = np.array([1 / (n_groups * comb(n_groups - 1, int(subset).bit_count()))
                            for subset in subsets])
        contributions[phase] = ((scores[:, subsets | flag] - scores[:, subsets]) * weights).sum(axis=1)
    effects = pd.DataFrame(contributions, index=episodes.index)
    assert np.allclose(effects.sum(axis=1), scores[:, -1] - scores[:, 0])
    direction = np.where(model.predict(values) == "success", 1, -1)
    support = effects.mul(direction, axis=0)
    main_phase = support.idxmax(axis=1).where(support.max(axis=1).gt(1e-12), "reference")
    explanations = pd.DataFrame({
        "reference_score": scores[:, 0], "supporting_phase": main_phase,
        **{f"score_effect_{phase}": effects[phase] for phase in groups},
    }, index=episodes.index)
    tree = model.named_steps.get("decisiontreeclassifier")
    if tree is not None:
        inputs = model[:-1].transform(values)
        names = model[:-1].get_feature_names_out(columns)
        paths = tree.decision_path(inputs)
        rules = []
        for i, row in enumerate(inputs):
            nodes = paths.indices[paths.indptr[i]:paths.indptr[i + 1]]
            conditions = []
            for node in nodes[:-1]:
                feature = tree.tree_.feature[node]
                operator = "<=" if tree.tree_.children_left[node] in nodes else ">"
                conditions.append(f"{names[feature]} {operator} {tree.tree_.threshold[node]:.4f} "
                                  f"(observed {row[feature]:.4f})")
            rules.append(" AND ".join(conditions))
        explanations["decision_path"] = rules
    return explanations


def train_selection():
    originals = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    assert originals[KEY].is_unique and set(originals[LABEL]) == set(LABELS)
    choices = candidates(originals)
    eligible = originals.loc[episode_quality(originals).eq("single_opening")]
    make_synthetic = build_augmentation(eligible, .5)
    allowed = set(eligible[KEY])

    def augmentation(keys):
        return make_synthetic(tuple(key for key in keys if key in allowed))

    outer_repeats = 3
    outer = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=outer_repeats, random_state=SEED)
    nested = np.full((outer_repeats, len(originals)), "", dtype="<U7")
    fold_rows = []
    with threadpool_limits(limits=1):
        for fold, (tr, va) in enumerate(outer.split(originals, strata(originals))):
            train, valid = originals.iloc[tr], originals.iloc[va]
            winner = compare(train, choices, augmentation, splits=4, repeats=2,
                             seed=SEED + fold).iloc[0]["candidate"]
            model, added = fit_candidate(choices[winner], train, augmentation)
            predicted = model.predict(valid[choices[winner][0]].to_numpy())
            nested[fold // CV_SPLITS, va] = predicted
            fold_rows.extend({KEY: key, "repeat": fold // CV_SPLITS + 1,
                              "fold": fold % CV_SPLITS + 1, "candidate": winner,
                              "added_rows": added, "prediction": pred}
                             for key, pred in zip(valid[KEY], predicted, strict=True))
            print(f"Selection fold {fold + 1}/{CV_SPLITS * outer_repeats}: {winner}", flush=True)
        assert np.isin(nested, LABELS).all()
        ranking = compare(originals, choices, augmentation, splits=CV_SPLITS, repeats=5, seed=SEED)
        winner = ranking.iloc[0]["candidate"]
        columns, _, condition = choices[winner]
        model, added = fit_candidate(choices[winner], originals, augmentation)
    majority_labels = originals.groupby(DOMAIN)[LABEL].agg(lambda labels: labels.mode().iat[0]).to_dict()
    saved = {"estimator": model, "candidate": winner, "columns": columns,
             "reference": originals[columns].median().to_numpy(),
             "development_ids": originals[KEY].tolist(), "majority_labels": majority_labels,
             "training_rows": len(originals) + added, "augmentation": condition}
    CLASSIFICATION_RESULTS.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(CLASSIFICATION_RESULTS / "selection_candidates.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(CLASSIFICATION_RESULTS / "selection_oof.csv", index=False)
    nested_scores = pd.DataFrame([split_scores(originals, values) for values in nested])
    nested_scores.assign(repeat=np.arange(1, outer_repeats + 1)).to_csv(
        CLASSIFICATION_RESULTS / "selection_nested_cv.csv", index=False)
    with FINAL_MODEL.open("wb") as output:
        pickle.dump(saved, output)
    print(ranking[["candidate", "accuracy", "balanced_accuracy", "domain_balanced_accuracy"]]
          .head(10).to_string(index=False))
    print(f"Selected {winner}; development rows {saved['training_rows']}; "
          f"nested accuracy {nested_scores['accuracy'].mean():.1%}", flush=True)
