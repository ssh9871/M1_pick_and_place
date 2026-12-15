# 놓기 동작을 설명하는 군집 후보를 비교하고 선택된 중심과 대표 궤적을 저장한다.
import pickle

import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from classify import PCA_COMPONENTS, fit_projection, strata
from preprocess import (
    ACTIVE, ARM, CLASSIFICATION_FEATURES, CLUSTERING_RESULTS, DATA, DATA_ROOT, DOMAIN, GROUPS, ID, KEY,
    LABEL, META, PLACEMENT_FEATURES,
    PREPROCESSING_RESULTS, RELEASE, RELEASE_COMPARISON_WINDOW_S, RELEASE_HALF_WINDOW_S,
    RELEASE_WINDOW_FEATURES, SEED, episode_path, fit_scaler, grip_boundaries, joint_travel,
    read_episode, standardize,
)


matplotlib.use("Agg")
from matplotlib import pyplot as plt


N_CLUSTERS = 2
CV_SPLITS = 5
CV_REPEATS = 5
CLUSTERING_PLOTS = CLUSTERING_RESULTS / "plots"
FINAL_CLUSTERS = CLUSTERING_RESULTS / "clustering_models.pkl"
OPENING_TIME = "annotated_opening_seconds"
RELEASE_MOTION = [
    *PLACEMENT_FEATURES, "instant_wrist_abs_speed",
    *[f"after_release_{joint}_mean_abs_speed" for joint in ARM if joint.startswith("wr_")],
]
FEATURE_SETS = {
    "whole_pca8": CLASSIFICATION_FEATURES,
    "placement": PLACEMENT_FEATURES,
    "wrist": [PLACEMENT_FEATURES[0], "instant_wrist_abs_speed"],
    "hand": [PLACEMENT_FEATURES[1]],
    "release_motion": RELEASE_MOTION,
    "release_windows": RELEASE_WINDOW_FEATURES,
    "release_pose": [f"release_position_{joint}" for joint in ("el_p", "wr_p", "wr_r", "wr_y")],
}
CANDIDATES = (
    ("whole_pca8", "pooled_z", "ward"),
    ("placement", "pooled_z", "ward"),
    ("placement", "pooled_z", "kmeans"),
    ("placement", "source_z", "ward"),
    ("placement", "source_z", "kmeans"),
    ("placement", "source_rank", "ward"),
    ("wrist", "source_z", "ward"),
    ("hand", "source_z", "ward"),
    ("release_motion", "source_z", "ward"),
    ("release_motion", "source_z", "kmeans"),
    ("release_motion", "source_rank", "ward"),
    ("release_windows", "pooled_z", "ward"),
    ("release_windows", "source_z", "ward"),
    ("release_windows", "source_z", "kmeans"),
    ("release_windows", "source_rank", "ward"),
    ("release_pose", "source_z", "ward"),
    ("release_pose", "source_z", "kmeans"),
)


def window_speed(time, travel, center):
    before = np.maximum(time[0], center - RELEASE_HALF_WINDOW_S)
    after = np.minimum(time[-1], center + RELEASE_HALF_WINDOW_S)
    return (np.interp(after, time, travel) - np.interp(before, time, travel)) / (after - before)


def cluster_distances(values, partition):
    return cdist(values, partition["centers"])


def fit_ward(values, n_clusters=N_CLUSTERS):
    labels = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(values)
    centers = np.array([values[labels == group].mean(axis=0) for group in range(n_clusters)])
    return {"centers": centers}, labels


def with_release_motion(episodes):
    wrist_velocities = [f"release_velocity_{joint}" for joint in ARM if joint.startswith("wr_")]
    wrist_speed = episodes[wrist_velocities].abs().mean(axis=1).rename("instant_wrist_abs_speed")
    return pd.concat([episodes, wrist_speed], axis=1)


def fit_cluster_transform(episodes, feature_set, calibration):
    features = episodes[META + FEATURE_SETS[feature_set]]
    if feature_set == "whole_pca8":
        scaler, pca, _ = fit_projection(features, PCA_COMPONENTS)
        return {"scaler": scaler, "pca": pca}
    scaler = fit_scaler(features)
    transform = {"scaler": scaler}
    if calibration != "pooled_z":
        columns = scaler.feature_names_in_
        transform["domain_scalers"] = {
            domain: (StandardScaler() if calibration == "source_z" else QuantileTransformer(
                n_quantiles=len(group), output_distribution="uniform", random_state=SEED
            )).fit(group[columns])
            for domain, group in features.groupby(DOMAIN)
        }
    return transform


def cluster_values(model, episodes):
    if "domain_scalers" in model:
        values = np.empty((len(episodes), model["scaler"].n_features_in_))
        for domain, positions in episodes.groupby(DOMAIN).indices.items():
            values[positions] = standardize(model["domain_scalers"][domain], episodes.iloc[positions])
        return values
    values = standardize(model["scaler"], episodes)
    return model["pca"].transform(values) if "pca" in model else values


def fit_partition(values, algorithm, n_clusters=N_CLUSTERS):
    if algorithm == "ward":
        return fit_ward(values, n_clusters)
    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=SEED).fit(values)
    return {"centers": kmeans.cluster_centers_}, kmeans.labels_


def outcome_scores(episodes, labels, success_cluster):
    success = episodes[LABEL].eq("success").to_numpy()
    predicted = labels == success_cluster
    return {
        domain: balanced_accuracy_score(success[positions], predicted[positions])
        for domain, positions in episodes.groupby(DOMAIN).indices.items()
    }


def success_cluster_from_training(episodes, labels):
    return int(np.mean(list(outcome_scores(episodes, labels, 1).values())) > .5)


def both_sources_use_both_clusters(episodes, labels):
    return all(len(np.unique(labels[positions])) == N_CLUSTERS
               for positions in episodes.groupby(DOMAIN).indices.values())


def group_profiles(episodes, values, labels, centers, feature_names, report_features, opening):
    profiles = []
    for group, center in enumerate(centers):
        positions = np.flatnonzero(labels == group)
        # 군집 평균에 가장 가까운 학습 원본을 대표로 고른다.
        representative = positions[np.linalg.norm(values[positions] - center, axis=1).argmin()]
        episode = episodes.iloc[representative]
        members = episodes.iloc[positions]
        profiles.append({
            "cluster": group, "size": len(positions),
            "representative_key": episode[KEY], "representative_id": int(episode[ID]),
            "representative_domain": episode[DOMAIN], "representative_side": episode[ACTIVE],
            "development_ids": " ".join(members[KEY]),
            "median_annotated_opening_seconds": opening.iloc[positions].dropna().median(),
            **{f"median_{name}": members[name].median() for name in report_features},
            **{f"center_{name}": value for name, value in zip(feature_names, center, strict=True)},
        })
    return profiles


def plot_trajectory(episode, output):
    frames = read_episode(episode_path(episode), episode[DOMAIN])
    time = frames["timestamp"].to_numpy()
    relative_time = time - time[int(episode[RELEASE])]
    side = episode[ACTIVE]
    groups = GROUPS[side]
    grip = frames[groups["hand"]].mean(axis=1).to_numpy()
    _, _, closure = grip_boundaries(grip)
    width = RELEASE_COMPARISON_WINDOW_S
    approach = (-2 * width, -width, "#cedbe9")
    pre_release = (-width, 0, "#9dbed8")
    after_release = (0, width, "#e3d2ab")
    observations = [("Finger closure", closure, "Normalized", (pre_release, after_release))]
    for part, name, spans in (
        ("wrist", "Wrist speed", (approach, pre_release)),
        ("arm", "Arm speed", (approach, pre_release)),
        ("wrist_tilt", "Wrist pitch and roll speed", (pre_release,)),
    ):
        speed = window_speed(time, joint_travel(frames, groups[part]), time)
        observations.append((name, speed, "CSV units/s", spans))
    figure, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True, layout="constrained")
    figure.suptitle(f"Representative episode {episode[KEY]} | {side.upper()} hand")
    visible = np.abs(relative_time) <= 1.1
    for axis, (title, series, unit, spans) in zip(axes, observations, strict=True):
        axis.plot(relative_time[visible], series[visible], marker=".", markersize=3)
        for start, end, color in spans:
            axis.axvspan(start, end, color=color, alpha=.5)
        axis.axvline(0, color="0.45", linestyle="--")
        axis.set(title=title, ylabel=unit, xlim=(-1, 1))
    axes[-1].set_xlabel("Seconds from estimated release")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120)
    plt.close(figure)


def measure_opening_times(episodes):
    annotations = pd.read_csv(DATA_ROOT / "annotations" / "phase_boundaries.csv").set_index(ID)
    times = pd.Series(np.nan, index=episodes.index, name=OPENING_TIME)
    for index, episode in episodes.loc[episodes[DOMAIN] == "real"].iterrows():
        frames = read_episode(episode_path(episode), "real")
        release = int(annotations.loc[episode[ID], "release_frame"])
        if not 0 < release < len(frames):
            raise ValueError(f"Invalid annotated release frame for {episode[KEY]}")
        time = frames["timestamp"].to_numpy()
        grip = frames[GROUPS[episode[ACTIVE]]["hand"]].mean(axis=1).to_numpy()
        rest = np.median(grip[-15:])
        before = grip[release - 1]
        target = rest + .1 * (before - rest)
        crossed = np.flatnonzero(np.sign(before - rest) * (grip[release:] - target) <= 0)
        if len(crossed):
            times.at[index] = time[release + crossed[0]] - time[release]
    return times


def opening_error_rows(observed, assigned, group_medians, overall_median):
    known = observed.notna().to_numpy()
    actual = observed.to_numpy()[known]
    predicted = pd.Series(assigned[known]).map(group_medians).fillna(overall_median).to_numpy()
    return np.column_stack((np.abs(actual - predicted), np.abs(actual - overall_median)))


def cross_validate(originals, opening, folds, feature_set, calibration, algorithm):
    distances, silhouettes, source_ari, outcome_ari, opening_errors = [], [], [], [], []
    coverage, source_scores = [], []
    for train_indices, validation_indices in folds:
        train, validation = originals.iloc[train_indices], originals.iloc[validation_indices]
        transform = fit_cluster_transform(train, feature_set, calibration)
        partition, train_labels = fit_partition(cluster_values(transform, train), algorithm)
        values = cluster_values(transform, validation)
        center_distances = cluster_distances(values, partition)
        distances.extend(center_distances.min(axis=1))
        assigned = center_distances.argmin(axis=1)
        source_ari.append(adjusted_rand_score(validation[DOMAIN], assigned))
        outcome_ari.append(adjusted_rand_score(validation[LABEL], assigned))
        coverage.append(both_sources_use_both_clusters(validation, assigned))
        success_cluster = success_cluster_from_training(train, train_labels)
        source_scores.append(outcome_scores(validation, assigned, success_cluster))
        train_opening = opening.iloc[train_indices]
        group_medians = train_opening.groupby(train_labels).median()
        opening_errors.extend(opening_error_rows(
            opening.iloc[validation_indices], assigned, group_medians, train_opening.median()
        ))
        if 1 < len(np.unique(assigned)) < len(assigned):
            silhouettes.append(silhouette_score(values, assigned))
    assert len(distances) == CV_REPEATS * len(originals)
    assert len(opening_errors) == CV_REPEATS * opening.notna().sum()
    opening_mae, baseline_mae = np.asarray(opening_errors).mean(axis=0)
    source_accuracy = pd.DataFrame(source_scores).mean()
    return {
        "cv_mean_nearest_distance": np.mean(distances),
        "cv_mean_silhouette": np.mean(silhouettes) if silhouettes else np.nan,
        "cv_silhouette_folds": len(silhouettes),
        "cv_folds": len(folds),
        "cv_mean_source_ari": np.mean(source_ari),
        "cv_mean_outcome_ari": np.mean(outcome_ari),
        "cv_both_sources_clustered_folds": sum(coverage),
        "cv_macro_outcome_balanced_accuracy": source_accuracy.mean(),
        "cv_worst_source_outcome_balanced_accuracy": source_accuracy.min(),
        **{f"cv_{domain}_outcome_balanced_accuracy": source_accuracy[domain] for domain in DATA},
        "cv_real_opening_mae_seconds": opening_mae,
        "cv_real_baseline_mae_seconds": baseline_mae,
    }


def select_candidate(comparison):
    eligible = ((comparison["cv_both_sources_clustered_folds"] >= .8 * comparison["cv_folds"])
                & (comparison["cv_mean_source_ari"] <= .15))
    return comparison.assign(eligible=eligible).sort_values(
        ["eligible", "cv_worst_source_outcome_balanced_accuracy",
         "cv_macro_outcome_balanced_accuracy", "cv_mean_source_ari"],
        ascending=[False, False, False, True], kind="stable",
    )


def check_clustering():
    episodes = pd.DataFrame({DOMAIN: ["real", "sim", "real", "sim"],
                             LABEL: ["success", "fail", "fail", "success"]})
    for column in META:
        if column not in episodes:
            episodes[column] = 0
    episodes[PLACEMENT_FEATURES[1]] = [2., 10., 1., 11.]
    transform = fit_cluster_transform(episodes, "hand", "source_z")
    values = cluster_values(transform, episodes)
    assert np.array_equal(values.ravel(), [1., -1., -1., 1.])
    labels = (values[:, 0] > 0).astype(int)
    assert both_sources_use_both_clusters(episodes, labels)
    assert success_cluster_from_training(episodes, labels) == 1
    assert outcome_scores(episodes, labels, 1) == {"real": 1., "sim": 1.}


def main():
    check_clustering()
    originals = with_release_motion(pd.read_csv(PREPROCESSING_RESULTS / "features.csv"))
    assert originals[KEY].is_unique
    if not set(RELEASE_WINDOW_FEATURES).issubset(originals.columns):
        raise ValueError("Release-window features are missing; run preprocess.py again")
    opening = measure_opening_times(originals)
    splitter = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
    folds = list(splitter.split(originals, strata(originals)))
    comparisons = []
    for feature_set, calibration, algorithm in CANDIDATES:
        scores = cross_validate(originals, opening, folds, feature_set, calibration, algorithm)
        comparisons.append({"method": f"{feature_set}_{calibration}_{algorithm}", "feature_set": feature_set,
                            "calibration": calibration, "algorithm": algorithm, "k": N_CLUSTERS, **scores})
    comparisons = select_candidate(pd.DataFrame(comparisons))
    selected = comparisons.iloc[0].to_dict()
    feature_set, calibration, algorithm = (selected[key] for key in ("feature_set", "calibration", "algorithm"))
    transform = fit_cluster_transform(originals, feature_set, calibration)
    values = cluster_values(transform, originals)
    partition, labels = fit_partition(values, algorithm)
    report_features = list(dict.fromkeys(PLACEMENT_FEATURES + FEATURE_SETS[feature_set]))
    feature_names = ([f"pc{i + 1}" for i in range(values.shape[1])] if "pca" in transform
                     else transform["scaler"].feature_names_in_)
    success_cluster = success_cluster_from_training(originals, labels)
    profiles = group_profiles(originals, values, labels, partition["centers"],
                              feature_names, report_features, opening)
    episodes = originals.set_index(KEY, drop=False)
    for profile in profiles:
        plot_trajectory(episodes.loc[profile["representative_key"]],
                        CLUSTERING_PLOTS / f"final_{algorithm}_{profile['cluster']}.png")

    assigned_distance = cluster_distances(values, partition)[np.arange(len(values)), labels]
    max_distance = pd.Series(assigned_distance).groupby(labels).max().to_dict()
    assignments = originals[META + report_features].assign(
        method=selected["method"], cluster=labels, distance=assigned_distance, **{OPENING_TIME: opening}
    )
    summary = pd.DataFrame([{
        **selected, "development_source_ari": adjusted_rand_score(originals[DOMAIN], labels),
        "development_outcome_ari": adjusted_rand_score(originals[LABEL], labels),
        "real_development_annotated": opening.notna().sum(), "success_cluster": success_cluster,
    }])
    comparisons.assign(selected=comparisons.index == comparisons.index[0]).to_csv(
        CLUSTERING_RESULTS / "clustering_method_comparison.csv", index=False
    )
    assignments.to_csv(CLUSTERING_RESULTS / "clustering_final_development.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(profiles).to_csv(CLUSTERING_RESULTS / "clustering_video_review.csv", index=False,
                                  encoding="utf-8-sig")
    summary.to_csv(CLUSTERING_RESULTS / "clustering_cv.csv", index=False)
    with FINAL_CLUSTERS.open("wb") as output:
        pickle.dump({"partition": partition, "profiles": profiles, "max_distance": max_distance,
                     "overall_opening_seconds": opening.median(), "method": selected["method"],
                     "report_features": report_features, "success_cluster": success_cluster,
                     **transform, "development_ids": originals[KEY].tolist()}, output)
    print(summary.to_string(index=False))
    print(pd.crosstab([assignments[DOMAIN], assignments[LABEL]], assignments["cluster"]).to_string())


if __name__ == "__main__":
    main()
