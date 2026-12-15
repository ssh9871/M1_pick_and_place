"""Test Ward clusters for the existing approach and transport features."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from classify import strata
from cluster import (
    CV_REPEATS, CV_SPLITS, FEATURE_SETS, cluster_distances, cluster_values,
    fit_cluster_transform, fit_ward,
)
from preprocess import CLUSTERING_RESULTS, DOMAIN, KEY, META, PREPROCESSING_RESULTS, SEED, read_test


PHASE_FEATURES = {
    "before_grasp": ["before_grasp_wr_p_p95_abs_speed", "before_grasp_wr_r_p95_abs_speed", "before_grasp_grip_std"],
    "carry": ["carry_wr_p_p95_abs_speed", "carry_wr_r_p95_abs_speed", "carry_grip_variation"],
}
CALIBRATIONS = ("source_z", "pooled_z")
NULL_REPEATS = 399


def fit_and_assign(train, evaluation, phase, calibration):
    transform = fit_cluster_transform(train, phase, calibration)
    train_values = cluster_values(transform, train)
    partition, labels = fit_ward(train_values)
    # Keep cluster IDs in order of the mean of the two standardized wrist-speed inputs.
    order = partition["centers"][:, :2].mean(axis=1).argsort()
    partition["centers"] = partition["centers"][order]
    labels = order.argsort()[labels]
    values = cluster_values(transform, evaluation)
    distances = cluster_distances(values, partition)
    return train_values, labels, values, distances


def silhouette(values, labels):
    return silhouette_score(values, labels) if 1 < len(np.unique(labels)) < len(values) else np.nan


def gaussian_null(development, test, phase):
    """Simulate one Gaussian per source, preserving its fitted mean and covariance."""
    columns = PHASE_FEATURES[phase]
    train, validation = development[META + columns].copy(), test[META + columns].copy()
    groups = [(group.index, validation.index[validation[DOMAIN].eq(domain)], group[columns].mean().to_numpy(),
               group[columns].cov().to_numpy()) for domain, group in development.groupby(DOMAIN)]
    rng = np.random.default_rng(SEED)
    scores = {calibration: [] for calibration in CALIBRATIONS}
    for _ in range(NULL_REPEATS):
        for train_index, valid_index, mean, covariance in groups:
            draw = rng.multivariate_normal(mean, covariance, size=len(train_index) + len(valid_index))
            train.loc[train_index, columns] = draw[:len(train_index)]
            validation.loc[valid_index, columns] = draw[len(train_index):]
        for calibration in CALIBRATIONS:
            _, _, values, distances = fit_and_assign(train, validation, phase, calibration)
            scores[calibration].append(silhouette(values, distances.argmin(axis=1)))
    return {calibration: np.array(values) for calibration, values in scores.items()}


def fold_metrics(development, test, folds, phase, calibration, reference):
    rows = []
    for train_indices, valid_indices in folds:
        train, valid = development.iloc[train_indices], development.iloc[valid_indices]
        evaluation = pd.concat([valid, test], ignore_index=True)
        _, _, values, distances = fit_and_assign(train, evaluation, phase, calibration)
        assigned = distances.argmin(axis=1)
        validation_labels, test_labels = assigned[:len(valid)], assigned[len(valid):]
        rows.append({
            "phase": phase, "calibration": calibration,
            "validation_silhouette": silhouette(values[:len(valid)], validation_labels),
            "validation_clusters_used": len(np.unique(validation_labels)),
            "test_ari_to_full_development_fit": adjusted_rand_score(reference, test_labels),
        })
    return pd.DataFrame(rows)


def main():
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = read_test(development[KEY].tolist())
    assert development[KEY].is_unique and (len(development), len(test)) == (72, 19)
    FEATURE_SETS.update(PHASE_FEATURES)
    splitter = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
    folds = list(splitter.split(development, strata(development)))

    summaries, fold_rows, profile_rows, test_rows = [], [], [], []
    with threadpool_limits(limits=1):
        null_scores = {phase: gaussian_null(development, test, phase) for phase in PHASE_FEATURES}
        for phase, calibration in product(PHASE_FEATURES, CALIBRATIONS):
            columns = PHASE_FEATURES[phase]
            elbow = f"{phase}_el_p_p95_abs_speed"
            train_values, train_labels, test_values, distances = fit_and_assign(development, test, phase, calibration)
            assigned = distances.argmin(axis=1)
            test_silhouette = silhouette(test_values, assigned)
            null = null_scores[phase][calibration]
            cv = fold_metrics(development, test, folds, phase, calibration, assigned)
            fold_rows.append(cv.assign(fold=np.arange(1, len(cv) + 1)))
            summaries.append({
                "phase": phase, "calibration": calibration, "k": 2,
                "development_silhouette": silhouette(train_values, train_labels),
                "cv_mean_silhouette": cv.validation_silhouette.mean(),
                "cv_folds_with_two_clusters": cv.validation_clusters_used.eq(2).sum(),
                "cv_folds": len(cv),
                "test_silhouette": test_silhouette,
                "test_source_ari": adjusted_rand_score(test[DOMAIN], assigned),
                "test_refit_median_ari": cv.test_ari_to_full_development_fit.median(),
                "test_refit_p25_ari": cv.test_ari_to_full_development_fit.quantile(.25),
                "null_test_silhouette_median": np.nanmedian(null),
                "null_test_silhouette_p95": np.nanquantile(null, .95),
                "null_usable_runs": np.isfinite(null).sum(),
                "null_gaussian_p_value": ((1 + np.count_nonzero(null >= test_silhouette)) / (NULL_REPEATS + 1)
                                          if np.isfinite(test_silhouette) else np.nan),
            })
            for split, episodes, labels, values in (
                ("development", development, train_labels, train_values), ("test", test, assigned, test_values)
            ):
                rows = episodes[[KEY, DOMAIN, *columns, elbow]].assign(cluster=labels)
                rows[[f"z_{column}" for column in columns]] = values
                if split == "test":
                    test_rows.append(rows.assign(phase=phase, calibration=calibration, distance=distances.min(axis=1)))
                for (domain, cluster), group in rows.groupby([DOMAIN, "cluster"]):
                    profile_rows.append({
                        "phase": phase, "calibration": calibration, "split": split,
                        "domain": domain, "cluster": cluster, "n": len(group),
                        **{f"median_{column}": group[column].median() for column in [*columns, elbow]},
                    })

    comparison = pd.DataFrame(summaries)
    assignments = pd.concat(test_rows, ignore_index=True)
    assert len(comparison) == 4 and len(fold_rows) == 4
    assert assignments.groupby(["phase", "calibration"])[KEY].nunique().eq(19).all()
    assert not assignments.duplicated(["phase", "calibration", KEY]).any()
    output = CLUSTERING_RESULTS / "phase_clustering"
    output.mkdir(exist_ok=True)
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.concat(fold_rows, ignore_index=True).to_csv(output / "folds.csv", index=False)
    pd.DataFrame(profile_rows).to_csv(output / "cluster_profiles.csv", index=False)
    assignments.to_csv(output / "test_assignments.csv", index=False)
    print(comparison.round(3).to_string(index=False))
    print(pd.crosstab([assignments.phase, assignments.calibration, assignments[DOMAIN]], assignments.cluster))


if __name__ == "__main__":
    main()
