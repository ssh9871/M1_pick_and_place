"""Compare episode clusters against an independently calculated arm-motion reference."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from cluster import CV_SPLITS
from placement_quality_experiment import SCORE
from preprocess import (
    CLASSIFICATION_FEATURES, CLUSTERING_RESULTS, DOMAIN, KEY, LABEL, META,
    PLACEMENT_FEATURES, PREPROCESSING_RESULTS, RELEASE_WINDOW_FEATURES, SEED, read_test,
)


OUTPUT = CLUSTERING_RESULTS / "motion_search"
SOURCE_NAMES = ("real", "sim")
BODY_GROUPS = ("arm", "shoulder", "elbow", "wrist", "tilt")
N_REPEATS = 3
SOURCE_TV_LIMIT = .25
STABILITY_LIMIT = .40
BASELINE = ("release_windows", "source_z", "ward", 2)
BRAKING = "approach_braking_arm_wrist/pooled_quantile/spectral/2"


def feature_sets(columns):
    phases = ("before_grasp", "carry", "after_release")
    relative = [column for column in columns if column.startswith(("elapsed_", "motion_"))
                and column.endswith(("_arm", "_wrist"))]
    approach_braking = [f"release_{group}_{suffix}" for group in BODY_GROUPS
                        for suffix in ("relative_speed", "braking")]
    recovery = [column for column in columns if column.startswith("recovery_")]
    opening = ["release_opening_speed", "pre_release_opening_share", "opening_strength",
               "release_grip_opening_rate"]
    return {
        "all_196": [column for column in columns if column not in META],
        "classic_117": CLASSIFICATION_FEATURES,
        "three_event_phases": [c for c in CLASSIFICATION_FEATURES if c.startswith(phases)],
        **{phase: [c for c in CLASSIFICATION_FEATURES if c.startswith(f"{phase}_")] for phase in phases},
        "before_grasp_wrist": ["before_grasp_wr_p_p95_abs_speed", "before_grasp_wr_r_p95_abs_speed",
                               "before_grasp_grip_std"],
        "carry_wrist_grip": ["carry_wr_p_p95_abs_speed", "carry_wr_r_p95_abs_speed", "carry_grip_variation"],
        "relative_timing": relative,
        "relative_activity": [c for c in relative if c.startswith("motion_")],
        "carry_relative_timing": ["carry_grip_variation", "carry_motion_fraction", "motion_middle_arm",
                                  "motion_middle_wrist", "elapsed_middle_arm", "elapsed_middle_wrist"],
        "release_windows": RELEASE_WINDOW_FEATURES,
        "release_concentration": RELEASE_WINDOW_FEATURES[:2],
        "placement_ratios": PLACEMENT_FEATURES,
        "approach_braking": approach_braking,
        "approach_arm_wrist": ["release_arm_relative_speed", "release_wrist_relative_speed"],
        "approach_braking_arm_wrist": ["release_arm_braking", "release_wrist_braking"],
        "approach_wrist_tilt": ["pre_release_wrist_tilt_speed_ratio", "release_tilt_relative_speed",
                                  "release_tilt_braking"],
        "release_opening": opening,
        "recovery": recovery,
        "release_recovery": [*RELEASE_WINDOW_FEATURES, *approach_braking, *recovery,
                             "post_release_arm_speed_ratio", *opening[::2]],
    }


def transform(train, evaluation, columns, method):
    keep = [column for column in columns if train[column].nunique() > 1]
    values = train[keep].to_numpy(dtype=float, copy=True)
    future = evaluation[keep].to_numpy(dtype=float, copy=True)
    if method == "source_z":
        for source in SOURCE_NAMES:
            source_train = train[DOMAIN].eq(source).to_numpy()
            source_eval = evaluation[DOMAIN].eq(source).to_numpy()
            scaler = StandardScaler().fit(values[source_train])
            if source_eval.any():
                future[source_eval] = scaler.transform(future[source_eval])
            values[source_train] = scaler.transform(values[source_train])
        return values, future, keep
    if method == "source_filtered_z":
        source_means = train.groupby(DOMAIN)[keep].transform("mean").to_numpy()
        source_fraction = ((source_means - values.mean(axis=0)) ** 2).mean(axis=0) / values.var(axis=0)
        selected = source_fraction <= .20
        if selected.sum() < 2:
            return None
        keep = list(np.array(keep)[selected])
        values, future = values[:, selected], future[:, selected]
    scaler = (QuantileTransformer(n_quantiles=min(50, len(train)), output_distribution="normal", random_state=SEED)
              if method == "pooled_quantile" else StandardScaler())
    values, future = scaler.fit_transform(values), scaler.transform(future)
    if method == "pooled_pca6" and values.shape[1] > 6:
        pca = PCA(n_components=6, svd_solver="full").fit(values)
        values, future = pca.transform(values), pca.transform(future)
    return values, future, keep


def fit_assign(values, evaluation, algorithm, parameter):
    if algorithm == "dbscan":
        min_samples = 4
        distances = cdist(values, values)
        neighbor = np.partition(distances, min_samples - 1, axis=1)[:, min_samples - 1]
        eps = max(np.quantile(neighbor, parameter), 1e-8)
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(values)
        labels = model.labels_
        core = model.core_sample_indices_
        if core.size == 0:
            return labels, np.full(len(evaluation), -1), np.full(len(evaluation), np.nan)
        distances = cdist(evaluation, values[core])
        nearest = distances.argmin(axis=1)
        distance = distances[np.arange(len(evaluation)), nearest]
        return labels, np.where(distance <= eps, labels[core[nearest]], -1), distance
    k = parameter
    if algorithm.startswith("gmm_"):
        model = GaussianMixture(n_components=k, covariance_type=algorithm[4:], n_init=2,
                                reg_covar=.01, random_state=SEED).fit(values)
        assigned = model.predict(evaluation)
        return model.predict(values), assigned, 1 - model.predict_proba(evaluation).max(axis=1)
    if algorithm == "kmeans":
        model = KMeans(n_clusters=k, n_init=8, random_state=SEED).fit(values)
        labels, prototypes = model.labels_, model.cluster_centers_
    else:
        if algorithm == "spectral":
            scale = max(np.median(pdist(values, "sqeuclidean")), 1e-8)
            affinity = np.exp(-cdist(values, values, "sqeuclidean") / scale)
            labels = SpectralClustering(n_clusters=k, affinity="precomputed", assign_labels="cluster_qr",
                                        random_state=SEED).fit_predict(affinity)
        else:
            linkage = "average" if algorithm == "kmedoids" else algorithm
            labels = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(values)
        if algorithm == "kmedoids":
            distances = cdist(values, values)
            for _ in range(30):
                medoids = []
                for group in range(k):
                    members = np.flatnonzero(labels == group)
                    medoids.append(members[distances[np.ix_(members, members)].sum(axis=0).argmin()])
                updated = distances[:, medoids].argmin(axis=1)
                updated[medoids] = np.arange(k)
                if np.array_equal(labels, updated):
                    break
                labels = updated
            prototypes = values[medoids]
        else:
            prototypes = np.array([values[labels == group].mean(axis=0) for group in range(k)])
    distances = cdist(evaluation, prototypes)
    return labels, distances.argmin(axis=1), distances.min(axis=1)


def composition(sources, labels):
    groups = np.unique(labels)
    counts = np.array([np.bincount(np.searchsorted(groups, labels[sources == source]), minlength=len(groups))
                       for source in SOURCE_NAMES])
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    group_counts = counts[:, groups >= 0]
    return (abs(probabilities[0] - probabilities[1]).sum() / 2, group_counts.shape[1],
            group_counts.sum(axis=0).min() if group_counts.size else 0,
            bool(group_counts.size and (group_counts > 0).all()))


def score_predictions(train, y, sources, labels, assigned):
    scores = train[SCORE].to_numpy()
    groups = np.unique(labels[labels >= 0])
    medians = {g: np.median(scores[labels == g]) for g in groups}
    overall = np.median(scores)
    cluster_scores = np.array([medians.get(g, overall) for g in assigned])
    source_scores = np.array([np.median(scores[train[DOMAIN].eq(source)]) for source in SOURCE_NAMES])
    errors = np.abs(y - cluster_scores)
    gains = np.abs(y - overall) - errors
    source_gains = np.abs(y - source_scores[(sources == SOURCE_NAMES[1]).astype(int)]) - errors
    by_source = [sources == source for source in SOURCE_NAMES]
    stats = {"mae": np.mean([errors[mask].mean() for mask in by_source]),
             "gain": np.mean([gains[mask].mean() for mask in by_source]),
             "gain_vs_source_median": np.mean([source_gains[mask].mean() for mask in by_source]),
             **{f"{source}_gain": gains[mask].mean() for source, mask in zip(SOURCE_NAMES, by_source)}}
    return stats, cluster_scores, gains


def search(development, groups, folds):
    modes = ("pooled_z", "pooled_quantile", "pooled_pca6", "source_filtered_z", "source_z")
    algorithms = ("ward", "average", "complete", "kmeans", "kmedoids", "gmm_diag", "gmm_tied", "spectral")
    methods = [*product(algorithms, (2, 3, 4)), *product(("dbscan",), (.55, .70, .85))]
    outcomes = []
    for name, mode in product(groups, modes):
        if mode == "pooled_pca6" and len(groups[name]) <= 6:
            continue
        matrices = []
        for fit, valid in folds:
            train = development.iloc[fit]
            transformed = transform(train, development, groups[name], mode)
            if transformed is None:
                break
            values, evaluation, keep = transformed
            matrices.append((train, values, evaluation, valid, len(keep)))
        if len(matrices) != len(folds):
            continue
        sources = development[DOMAIN].to_numpy()
        observed = development[SCORE].to_numpy()
        for algorithm, parameter in methods:
            metrics, partitions = [], []
            for train, values, evaluation, valid, n_inputs in matrices:
                labels, assigned, _ = fit_assign(values, evaluation, algorithm, parameter)
                partitions.append(assigned)
                tv, k, min_size, mixed = composition(train[DOMAIN].to_numpy(), labels)
                val_tv, _, _, _ = composition(sources[valid], assigned[valid])
                stats, _, _ = score_predictions(train, observed[valid], sources[valid], labels, assigned[valid])
                metrics.append({**stats, "source_tv": val_tv, "train_source_tv": tv, "coverage": (assigned[valid] >= 0).mean(),
                                "eligible_fold": 2 <= k <= 4 and min_size >= 5 and mixed and tv <= SOURCE_TV_LIMIT,
                                "input_count": n_inputs})
            means = pd.DataFrame(metrics).mean().to_dict()
            stability = float(np.median([adjusted_rand_score(partitions[0], part) for part in partitions[1:]]))
            eligible = (means["eligible_fold"] >= .80 and means["source_tv"] <= .40
                        and means["coverage"] >= .85 and stability >= STABILITY_LIMIT)
            outcomes.append({"features": name, "transform": mode, "algorithm": algorithm, "parameter": parameter,
                             "eligible": eligible, "refit_median_ari": stability,
                             **{f"cv_{key}": value for key, value in means.items()}})
        if mode == "source_z":
            print(f"Compared {name}", flush=True)
    return pd.DataFrame(outcomes).sort_values(["eligible", "cv_gain", "refit_median_ari"], ascending=False)


def assess(development, test, groups, row):
    name, mode, algorithm, parameter = (row.features, row.transform, row.algorithm, row.parameter)
    parameter = float(parameter) if algorithm == "dbscan" else int(parameter)
    train_values, test_values, keep = transform(development, test, groups[name], mode)
    labels, assigned, distances = fit_assign(train_values, test_values, algorithm, parameter)
    sources = test[DOMAIN].to_numpy()
    y = test[SCORE].to_numpy()
    stats, scores, gains = score_predictions(development, y, sources, labels, assigned)
    rng = np.random.default_rng(SEED)
    by_source = [sources == source for source in SOURCE_NAMES]
    bootstraps = [rng.choice(gains[mask], size=(5000, mask.sum())).mean(axis=1) for mask in by_source]
    low, high = np.quantile(np.mean(bootstraps, axis=0), [.025, .975])
    tv, k, min_size, mixed = composition(sources, assigned)
    dev_tv, dev_k, dev_min, dev_mixed = composition(development[DOMAIN].to_numpy(), labels)
    show = assigned >= 0
    correlations = {f"{source}_rho": (spearmanr(y[mask], scores[mask]).statistic
                                      if np.unique(scores[mask]).size > 1 else np.nan)
                    for source, mask in zip(SOURCE_NAMES, by_source)}
    success = test[LABEL].eq("success").to_numpy()
    success_gains = {f"{source}_success_gain": gains[mask & success].mean()
                     for source, mask in zip(SOURCE_NAMES, by_source)}
    result = {**stats, **correlations, **success_gains, "gain_low": low, "gain_high": high,
              "source_tv": tv, "source_ari": adjusted_rand_score(sources, assigned),
              "outcome_ari": adjusted_rand_score(test[LABEL], assigned),
              "silhouette": silhouette_score(test_values[show], assigned[show]) if 2 <= k < show.sum() else np.nan,
              "k_used": k, "min_cluster": min_size, "all_clusters_mixed": mixed, "coverage": show.mean(),
              "development_source_tv": dev_tv, "development_k": dev_k, "development_min_cluster": dev_min,
              "development_all_clusters_mixed": dev_mixed, "used_features": " ".join(keep)}
    scores_by_key = test[[KEY, DOMAIN, LABEL, SCORE]].assign(cluster=assigned, score=scores, gain=gains, distance=distances)
    return result, (labels, assigned), scores_by_key


def review_braking_candidate():
    from matplotlib import pyplot as plt

    outcomes = pd.read_csv(OUTPUT / "test_comparison.csv")
    chosen = next(outcomes[outcomes.method.eq(BRAKING)].itertuples(index=False))
    refs = (SCORE, "motion_score_3_steps", "motion_score_5_steps")
    references = pd.read_csv(CLUSTERING_RESULTS / "placement_quality" / "episode_scores.csv",
                             usecols=[KEY, *refs]).drop_duplicates()
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = read_test(development[KEY].tolist())
    groups = feature_sets(development.columns)
    development = development.merge(references, on=KEY, validate="one_to_one")
    test = test.merge(references, on=KEY, validate="one_to_one")
    _, (labels, assigned), keys = assess(development, test, groups, chosen)
    source = test[DOMAIN].to_numpy()
    published = pd.read_csv(OUTPUT / "test_assignments.csv").query("method == @chosen.method")
    assert keys[KEY].tolist() == published[KEY].tolist() and np.array_equal(assigned, published.cluster)
    profiles = []
    for split, episodes, assignments in (("development", development, labels), ("test", test, assigned)):
        columns = [SCORE, *groups[chosen.features]]
        grouped = episodes[[DOMAIN, LABEL, *columns]].assign(cluster=assignments).groupby([DOMAIN, "cluster"])
        profiles.append(grouped[columns].median().add_prefix("median_").assign(
            n=grouped.size(), success=grouped[LABEL].agg(lambda x: x.eq("success").sum()), split=split).reset_index())
    pd.concat(profiles, ignore_index=True).to_csv(OUTPUT / "braking_cluster_profiles.csv", index=False)
    checks = []
    for duration, reference in zip((.48, .36, .60), refs, strict=True):
        train = development.assign(**{SCORE: development[reference]})
        stats, _, _ = score_predictions(train, test[reference].to_numpy(), source, labels, assigned)
        checks.append({"method": chosen.method, "reference_window_seconds": duration, **stats})
    simple = "post_release_arm_speed_ratio"
    for algorithm in ("ward", "kmeans"):
        fit, predicted, _ = fit_assign(development[[simple]].to_numpy(), test[[simple]].to_numpy(), algorithm, 2)
        stats, _, _ = score_predictions(development, test[SCORE].to_numpy(), source, fit, predicted)
        checks.append({"method": f"{simple}/{algorithm}/2", "reference_window_seconds": .48, **stats})
    pd.DataFrame(checks).to_csv(OUTPUT / "selected_sensitivity.csv", index=False)

    order = keys.loc[keys.cluster.ge(0)].groupby("cluster").score.first().sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 4.1), sharey=True, layout="constrained")
    for ax, domain, title, color in zip(axes, SOURCE_NAMES, ("Real episodes", "Simulated episodes"),
                                         ("#176e90", "#b25027"), strict=True):
        for index, (cluster, center) in enumerate(order.items()):
            points = keys.loc[keys[DOMAIN].eq(domain) & keys.cluster.eq(cluster), SCORE].sort_values()
            offsets = np.linspace(-.14, .14, len(points)) if len(points) > 1 else np.zeros(len(points))
            ax.scatter(index + offsets, points, color=color, alpha=.8, s=32, zorder=3)
            ax.scatter(index, center, marker="D", color="#252534", edgecolor="white", s=65, zorder=4)
        ax.set_xticks(range(len(order)), [f"Group {i + 1}" for i in range(len(order))])
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Post-release arm quietness (0–100)")
    fig.suptitle("Test episodes by assigned movement group", fontweight="bold")
    fig.supxlabel("Groups ordered by development median  ◆   Dots are individual test episodes", fontsize=9)
    fig.savefig(OUTPUT / "selected_motion_profiles.png", dpi=160)
    plt.close(fig)

    baseline = "/".join(map(str, BASELINE))
    scenarios = outcomes[outcomes.selected | outcomes.method.isin([BRAKING, baseline])]
    archive = pd.concat([development, test], ignore_index=True)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=73)
    splits = list(folds.split(archive, archive[DOMAIN] + archive[LABEL]))
    repeat_results, transfer_results = [], []
    for row in scenarios.itertuples(index=False):
        for fold, (fit, valid) in enumerate(splits):
            train, held = archive.iloc[fit], archive.iloc[valid]
            transformed = transform(train, held, groups[row.features], row.transform)
            if transformed is None:
                continue
            train_values, held_values, _ = transformed
            fit_labels, predicted, _ = fit_assign(train_values, held_values, row.algorithm, int(row.parameter))
            held_sources = held[DOMAIN].to_numpy()
            stats, _, _ = score_predictions(train, held[SCORE].to_numpy(), held_sources, fit_labels, predicted)
            _, _, _, mixed = composition(held_sources, predicted)
            repeat_results.append({"method": row.method, "repeat": fold // 5 + 1, "both_sources_in_every_cluster": mixed,
                                   **stats})
        if row.transform in ("source_z", "source_filtered_z"):
            continue
        for fit_source in SOURCE_NAMES:
            train, held = archive[archive[DOMAIN].eq(fit_source)], archive[archive[DOMAIN].ne(fit_source)]
            train_values, held_values, _ = transform(train, held, groups[row.features], row.transform)
            fit_labels, predicted, _ = fit_assign(train_values, held_values, row.algorithm, int(row.parameter))
            grouped = train.groupby(fit_labels)[SCORE].median()
            errors = (held[SCORE].to_numpy() - grouped.loc[predicted].to_numpy())
            baseline_errors = held[SCORE].to_numpy() - train[SCORE].median()
            transfer_results.append({"method": row.method, "train_source": fit_source, "test_n": len(held),
                                     "test_clusters": len(np.unique(predicted)), "mae": np.abs(errors).mean(),
                                     "baseline_mae": np.abs(baseline_errors).mean()})
    pd.DataFrame(repeat_results).groupby(["method", "repeat"]).mean().to_csv(OUTPUT / "resplit_check.csv")
    pd.DataFrame(transfer_results).to_csv(OUTPUT / "source_transfer_check.csv", index=False)


def main():
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = read_test(development[KEY].tolist())
    references = pd.read_csv(CLUSTERING_RESULTS / "placement_quality" / "episode_scores.csv",
                             usecols=[KEY, SCORE, "arm_motion_score", "wrist_tilt_motion_score"]).drop_duplicates()
    assert references[KEY].is_unique
    groups = feature_sets(development.columns)
    assert len(groups["all_196"]) == 196 and all(set(columns) <= set(development) for columns in groups.values())
    assert composition(np.array(["real", "real", "sim", "sim"]), np.array([0, 0, 1, 1])) == (1., 2, 2, False)
    development = development.merge(references, on=KEY, validate="one_to_one")
    test = test.merge(references, on=KEY, validate="one_to_one")
    assert (len(development), len(test)) == (72, 19)
    stratifier = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    folds = list(stratifier.split(development, development[DOMAIN] + development[LABEL]))
    OUTPUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        results = search(development, groups, folds)
        results.to_csv(OUTPUT / "development_comparison.csv", index=False)
        source_free = results[results["transform"].ne("source_z")]
        eligible = source_free[source_free.eligible]
        assert not eligible.empty
        config_columns = ["features", "transform", "algorithm", "parameter"]
        baseline = results[results[config_columns].eq(pd.Series(BASELINE, index=config_columns)).all(axis=1)]
        braking = results[results[config_columns].eq(pd.Series(
            ("approach_braking_arm_wrist", "pooled_quantile", "spectral", 2), index=config_columns)).all(axis=1)]
        shortlisted = pd.concat([eligible.head(5), source_free.groupby("features", sort=False).head(1),
                                 source_free.groupby("algorithm", sort=False).head(1), braking, baseline]).drop_duplicates()
        winner = tuple(eligible.iloc[0, :4])
        scored, assignments, profiles = [], [], []
        for row in shortlisted.itertuples(index=False):
            result, partitions, keys = assess(development, test, groups, row)
            name = f"{row.features}/{row.transform}/{row.algorithm}/{row.parameter:g}"
            scored.append({"method": name, "selected": (row.features, row.transform, row.algorithm, row.parameter) == winner,
                           **row._asdict(), **{f"test_{key}": value for key, value in result.items()}})
            assignments.append(keys.assign(method=name))
            for split, episodes, labels in zip(("development", "test"), (development, test), partitions):
                cols = [SCORE, "arm_motion_score", "wrist_tilt_motion_score", "release_wrist_motion_share",
                        "release_arm_motion_share", "release_arm_relative_speed", "release_wrist_relative_speed",
                        "post_release_arm_speed_ratio", "recovery_arm_relative_speed"]
                summary = episodes[[DOMAIN, LABEL, *cols]].assign(cluster=labels).groupby([DOMAIN, "cluster"])
                medians = summary[cols].median().add_prefix("median_")
                profiles.append(medians.assign(n=summary.size(), success=summary[LABEL].agg(lambda x: x.eq("success").sum()),
                                               method=name, split=split).reset_index())
    comparison = pd.DataFrame(scored)
    assert comparison.selected.sum() == 1 and len(assignments) == comparison.method.nunique()
    comparison.to_csv(OUTPUT / "test_comparison.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(OUTPUT / "test_assignments.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(OUTPUT / "cluster_profiles.csv", index=False)
    with threadpool_limits(limits=1):
        review_braking_candidate()
    print(f"Compared {len(results)} configurations in {len(folds)} folds. Test table has {len(comparison)} fixed candidates.")
    print(comparison[["method", "selected", "cv_gain", "refit_median_ari", "test_gain", "test_gain_low", "test_gain_high",
                      "test_source_tv", "test_all_clusters_mixed"]].head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
