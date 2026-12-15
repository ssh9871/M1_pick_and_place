# 분류 모델을 학습한다. PCA + RBF SVM 기준선은 별도로 재현할 수 있다.
import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.svm import SVC

from preprocess import (
    CLASSIFICATION_FEATURES, CLASSIFICATION_RESULTS, DOMAIN, KEY, LABEL, LABELS, META,
    PREPROCESSING_RESULTS, SEED, fit_scaler, standardize,
)


METHOD = "rbf_svm"
FINAL_MODEL = CLASSIFICATION_RESULTS / "classification_model.pkl"
BASELINE_MODEL = CLASSIFICATION_RESULTS / "classification_baseline_model.pkl"
RBF_PARAMETERS = {"C": [0.1, 1, 3, 10, 30], "gamma": [0.01, "scale", 0.1]}
CV_SPLITS = 5
CV_REPEATS = 5
PCA_COMPONENTS = 8
COMPONENT_COMPARISON = (4, PCA_COMPONENTS, 12, 16)


def predict_episodes(model, scaler, pca, episodes):
    values = pca.transform(standardize(scaler, episodes))
    return episodes[META].assign(
        prediction=model.predict(values), decision_score=model.decision_function(values),
        converged=model.fit_status_ == 0,
    )


def metrics(predictions):
    actual, predicted = predictions[LABEL], predictions["prediction"]
    # 혼동행렬의 행은 실제, 열은 예측 라벨이며 둘 다 실패, 성공 순서다.
    (fail_ok, missed_fail), (false_fail, success_ok) = confusion_matrix(actual, predicted, labels=LABELS).tolist()
    return {"n": len(predictions), "accuracy": (fail_ok + success_ok) / len(predictions),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "fail_as_fail": fail_ok, "fail_as_success": missed_fail,
            "success_as_fail": false_fail, "success_as_success": success_ok,
            "errors": missed_fail + false_fail}


def fit_svm(values, labels, parameters):
    model = SVC(kernel="rbf", tol=1e-3, max_iter=10000, **parameters).fit(values, labels)
    if model.fit_status_ != 0:
        raise RuntimeError(f"RBF SVM stopped before convergence: {parameters}")
    return model


def strata(episodes):
    return episodes[DOMAIN] + ":" + episodes[LABEL]


def fit_projection(episodes, n_components):
    scaler = fit_scaler(episodes)
    values = standardize(scaler, episodes)
    pca = PCA(n_components=n_components, svd_solver="full").fit(values)
    return scaler, pca, pca.transform(values)


def tune_svm(originals, n_components, prepare_training=None):
    splitter = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for train_indices, validation_indices in splitter.split(originals, strata(originals)):
        train, validation = originals.iloc[train_indices], originals.iloc[validation_indices]
        if prepare_training is not None:
            train = prepare_training(train)
        scaler, pca, values = fit_projection(train, n_components)
        folds.append((values, train[LABEL], pca.transform(standardize(scaler, validation)),
                      validation[LABEL]))
    best_score = -np.inf
    for parameters in ParameterGrid(RBF_PARAMETERS):
        scores = []
        for train, labels, validation, actual in folds:
            predicted = fit_svm(train, labels, parameters).predict(validation)
            scores.append(balanced_accuracy_score(actual, predicted))
        score = np.mean(scores)
        if score > best_score + 1e-12:
            best_parameters, best_score = parameters, score
    return best_parameters


def cross_validate(originals, n_components):
    splitter = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
    predictions = []
    for fold, (train_indices, validation_indices) in enumerate(splitter.split(originals, strata(originals))):
        train, validation = originals.iloc[train_indices], originals.iloc[validation_indices]
        scaler, pca, values = fit_projection(train, n_components)
        model = fit_svm(values, train[LABEL], tune_svm(train, n_components))
        predictions.append(predict_episodes(model, scaler, pca, validation).assign(
            repeat=fold // CV_SPLITS + 1))

    rows = []
    for _, group in pd.concat(predictions).groupby("repeat"):
        assert group[KEY].is_unique and set(group[KEY]) == set(originals[KEY])
        rows.append(metrics(group))
    scores = pd.DataFrame(rows)
    return {**scores.mean().to_dict(), "accuracy_sd": scores["accuracy"].std(ddof=0),
            "balanced_accuracy_sd": scores["balanced_accuracy"].std(ddof=0)}


def save_explained_variance(originals, scaler):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    values = standardize(scaler, originals)
    ratios = PCA(svd_solver="full").fit(values).explained_variance_ratio_
    components = np.arange(1, len(ratios) + 1)
    cumulative = np.cumsum(ratios)
    variance = pd.DataFrame({"component": components, "explained_variance_ratio": ratios,
                             "cumulative_explained_variance_ratio": cumulative})
    variance.to_csv(CLASSIFICATION_RESULTS / "pca_explained_variance.csv", index=False)

    cutoff = PCA_COMPONENTS - 1
    shown = min(24, len(components))
    figure, (upper, lower) = plt.subplots(2, 1, figsize=(8.5, 6), sharex=True, layout="constrained")
    figure.suptitle(f"PCA explained variance | {len(originals)} development episodes")
    upper.bar(components[:shown], 100 * ratios[:shown], color="#74a2c6", width=.72)
    upper.set_ylabel("Variance per component (%)")
    lower.plot(components[:shown], 100 * cumulative[:shown], color="#1e5176", marker=".", lw=1.7)
    lower.scatter(PCA_COMPONENTS, 100 * cumulative[cutoff], color="#b44d27", zorder=3)
    lower.annotate(f"{100 * cumulative[cutoff]:.1f}% at {PCA_COMPONENTS} components",
                   (PCA_COMPONENTS, 100 * cumulative[cutoff]), xytext=(12, -24),
                   textcoords="offset points", color="#923614")
    for axis in (upper, lower):
        axis.axvline(PCA_COMPONENTS, color="#b44d27", linestyle="--", lw=1)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    lower.set(xlabel=f"Principal components (first {shown} shown)", ylabel="Cumulative variance (%)",
              ylim=(0, 102), xticks=np.arange(1, shown + 1))
    figure.savefig(CLASSIFICATION_RESULTS / "pca_explained_variance.png", dpi=150)
    plt.close(figure)
    return cumulative


def train_baseline():
    originals = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")[META + CLASSIFICATION_FEATURES]
    assert originals[KEY].is_unique and set(originals[LABEL]) == set(LABELS)
    parameters = tune_svm(originals, PCA_COMPONENTS)
    scaler, pca, values = fit_projection(originals, PCA_COMPONENTS)
    model = fit_svm(values, originals[LABEL], parameters)
    majority_labels = originals.groupby(DOMAIN)[LABEL].agg(lambda labels: labels.mode().iat[0]).to_dict()
    CLASSIFICATION_RESULTS.mkdir(parents=True, exist_ok=True)
    cumulative = save_explained_variance(originals, scaler)
    comparison = pd.DataFrame([
        {"pca_components": components, "cumulative_explained_variance_ratio": cumulative[components - 1],
         **cross_validate(originals, components)}
        for components in COMPONENT_COMPARISON
    ])
    comparison.to_csv(CLASSIFICATION_RESULTS / "pca_component_cv.csv", index=False)
    summary = comparison.loc[comparison["pca_components"] == PCA_COMPONENTS].assign(
        model=METHOD, **parameters)
    summary.to_csv(CLASSIFICATION_RESULTS / "classification_cv.csv", index=False)
    with BASELINE_MODEL.open("wb") as output:
        pickle.dump({"estimator": model, "scaler": scaler, "pca": pca,
                     "development_ids": originals[KEY].tolist(), "majority_labels": majority_labels}, output)
    print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="reproduce the PCA-8 RBF SVM baseline")
    if parser.parse_args().baseline:
        train_baseline()
    else:
        from classification_selection import train_selection

        train_selection()


if __name__ == "__main__":
    main()
