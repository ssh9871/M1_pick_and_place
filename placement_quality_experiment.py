"""Evaluate whether placement clusters can summarize a continuous motion score."""

import pickle
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from classify import FINAL_MODEL
from cluster import (
    CV_REPEATS, CV_SPLITS, FEATURE_SETS, cluster_distances, cluster_values, fit_cluster_transform, fit_partition,
)
from preprocess import (
    ACTIVE, CLUSTERING_RESULTS, DOMAIN, GRASP, GROUPS, KEY, PREPROCESSING_RESULTS, RELEASE,
    SEED, episode_path, grip_boundaries, read_episode, read_test, release_window_features,
)


STEP_SECONDS = .12
WINDOW_STEPS = 4
AXES = {"arm": slice(None), "wrist_tilt": slice(4, 6)}
SCORE = "observed_motion_score"
ALTERNATE_WINDOWS = (3, 5)


def sampled_speed(time, joints, sample_time):
    samples = np.column_stack([np.interp(sample_time, time, channel) for channel in joints.T])
    return np.abs(np.diff(samples, axis=0)) / STEP_SECONDS


def relative_quietness(post_speed, carry_peak):
    return 100 * carry_peak / (carry_peak + post_speed)


def measure_episode(episode):
    frames = read_episode(episode_path(episode), episode[DOMAIN])
    groups = GROUPS[episode[ACTIVE]]
    time = frames.timestamp.to_numpy()
    arm = frames[groups["arm"]].to_numpy()
    onset = time[episode[RELEASE]]
    peak = time[0] + episode["placement_time"]
    peak_frame = np.abs(time - peak).argmin()
    grasp = time[episode[GRASP]]
    post_time = max(onset, peak) + STEP_SECONDS * np.arange(max(ALTERNATE_WINDOWS) + 1)
    carry_time = np.arange(grasp, min(onset, peak) - .35, STEP_SECONDS)
    if len(carry_time) <= WINDOW_STEPS or post_time[-1] > time[-1]:
        raise ValueError(f"Insufficient carry or post-release data for {episode[KEY]}")

    carry = sampled_speed(time, arm, carry_time)
    post = sampled_speed(time, arm, post_time)
    grip = frames[groups["hand"]].mean(axis=1).to_numpy()
    _, _, closure = grip_boundaries(grip)
    aligned = release_window_features(frames, groups, time, peak_frame, closure)
    row = {"opening_anchor_gap_seconds": peak - onset, **{f"peak_{key}": value for key, value in aligned.items()}}
    alternate_scores = {steps: [] for steps in ALTERNATE_WINDOWS}
    for name, axis in AXES.items():
        carry_peak = np.convolve(carry[:, axis].mean(axis=1), np.ones(WINDOW_STEPS) / WINDOW_STEPS,
                                 mode="valid").max()
        if carry_peak <= 0:
            raise ValueError(f"Missing carry reference speed for {episode[KEY]} ({name})")
        post_speed = post[:WINDOW_STEPS, axis].mean()
        row[f"{name}_post_speed_ratio"] = post_speed / carry_peak
        row[f"{name}_motion_score"] = relative_quietness(post_speed, carry_peak)
        for steps, values in alternate_scores.items():
            values.append(relative_quietness(post[:steps, axis].mean(), carry_peak))
    row[SCORE] = np.mean([row[f"{name}_motion_score"] for name in AXES])
    row.update({f"motion_score_{steps}_steps": np.mean(values) for steps, values in alternate_scores.items()})
    return row


def predict(train, valid, features, calibration, algorithm, k):
    transform = fit_cluster_transform(train, features, calibration)
    partition, labels = fit_partition(cluster_values(transform, train), algorithm, k)
    distances = cluster_distances(cluster_values(transform, valid), partition)
    nearest = distances.argmin(axis=1)
    medians = train.groupby(labels)[SCORE].median()
    # Rank by the development median so grade 1 always has the lowest motion score.
    rank = medians.rank(method="first").astype(int)
    minimum_size = int(pd.Series(labels).value_counts().min())
    scored = valid[[KEY, DOMAIN, SCORE, "arm_motion_score", "wrist_tilt_motion_score",
                    "opening_anchor_gap_seconds", *[f"motion_score_{steps}_steps" for steps in ALTERNATE_WINDOWS]]].assign(
        grade=rank.loc[nearest].to_numpy(), cluster_motion_score=medians.loc[nearest].to_numpy(),
        no_cluster_score=train[SCORE].median(),
        source_median_score=valid[DOMAIN].map(train.groupby(DOMAIN)[SCORE].median()),
        distance=distances.min(axis=1),
    )
    assert scored[KEY].equals(valid[KEY]) and scored["cluster_motion_score"].notna().all()
    return scored, minimum_size


def metrics(scored):
    by_source = scored.groupby(DOMAIN)
    scores = {}
    for name, group in [("macro", scored), *by_source]:
        for prefix, column in (("", "cluster_motion_score"), ("baseline_", "no_cluster_score"),
                               ("source_baseline_", "source_median_score")):
            errors = (group[SCORE] - group[column]).abs()
            scores[f"{name}_{prefix}mae"] = (
                errors.groupby(group[DOMAIN]).mean().mean() if name == "macro" else errors.mean()
            )
        if name != "macro":
            scores[f"{name}_rho"] = (spearmanr(group[SCORE], group["cluster_motion_score"]).statistic
                                     if group["cluster_motion_score"].nunique() > 1 else 0.)
    scores["macro_rho"] = np.mean([scores[f"{name}_rho"] for name in by_source.groups])
    return scores


def score_sensitivity(scored, development):
    results = {}
    for steps in ALTERNATE_WINDOWS:
        column = f"motion_score_{steps}_steps"
        for name, error in (
            ("macro_mae", (scored[column] - scored["cluster_motion_score"]).abs()),
            ("macro_baseline_mae", (scored[column] - development[column].median()).abs()),
        ):
            results[f"{name}_{steps}_steps"] = error.groupby(scored[DOMAIN]).mean().mean()
    return results


def bootstrap_improvement(scored):
    rng = np.random.default_rng(SEED)
    gain = (scored[SCORE] - scored["no_cluster_score"]).abs() - (scored[SCORE] - scored["cluster_motion_score"]).abs()
    by_source = [rng.choice(group.to_numpy(), size=(5000, len(group)), replace=True).mean(axis=1)
                 for _, group in gain.groupby(scored[DOMAIN])]
    return np.quantile(np.mean(by_source, axis=0), [.025, .975])


def main():
    assert np.allclose([relative_quietness(0, 1), relative_quietness(1, 1)], [100, 50])
    time = np.arange(5) * STEP_SECONDS
    assert np.allclose(sampled_speed(time, time[:, None] * 2, time), 2)
    with FINAL_MODEL.open("rb") as source:
        tree = pickle.load(source)
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = read_test(tree["development_ids"])
    episodes = pd.concat([development, test], ignore_index=True)
    assert episodes[KEY].is_unique
    measured = pd.DataFrame([measure_episode(row) for row in episodes.to_dict("records")])
    episodes = pd.concat([episodes, measured], axis=1)
    development, test = episodes.iloc[:len(development)], episodes.iloc[len(development):]
    FEATURE_SETS.update({
        "tree_inputs": tree["columns"],
        "peak_guide": [f"peak_{name}" for name in FEATURE_SETS["release_windows"]],
        "new_pre_release": ["release_arm_relative_speed", "release_tilt_relative_speed",
                            "release_arm_braking", "release_wrist_braking"],
        "new_pre_speed": ["release_arm_relative_speed", "release_wrist_relative_speed"],
        "new_braking": ["release_arm_braking", "release_wrist_braking"],
    })
    feature_sets = ("release_windows", "tree_inputs", "peak_guide", "new_pre_release", "new_pre_speed", "new_braking")
    methods = product(feature_sets, ("pooled_z", "source_z"), ("ward", "kmeans"), (2, 3))
    splitter = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
    folds = list(splitter.split(development, development[DOMAIN]))
    records, configurations = [], {}
    with threadpool_limits(limits=1):
        for configuration in methods:
            features, calibration, algorithm, k = configuration
            name = f"{features}_{calibration}_{algorithm}_k{k}"
            configurations[name] = configuration
            valid_predictions, minimum_sizes = [], []
            for train_index, valid_index in folds:
                train, valid = development.iloc[train_index], development.iloc[valid_index]
                prediction, size = predict(train, valid, *configuration)
                valid_predictions.append(prediction)
                minimum_sizes.append(size)
            predictions = pd.concat(valid_predictions, ignore_index=True)
            assert predictions[KEY].value_counts().eq(CV_REPEATS).all()
            records.append({
                "method": name, "features": features, "calibration": calibration, "algorithm": algorithm,
                "k": k, "cv_folds_with_all_train_clusters_at_least_5": np.count_nonzero(np.array(minimum_sizes) >= 5),
                **{f"cv_{metric}": value for metric, value in metrics(predictions).items()},
            })

        comparison = pd.DataFrame(records).sort_values("cv_macro_mae")
        eligible = comparison[comparison["cv_folds_with_all_train_clusters_at_least_5"].eq(len(folds))]
        guide = "release_windows_source_z_ward_k2"
        source_free = eligible[eligible["calibration"].eq("pooled_z")]
        best = source_free["method"].iloc[0]
        selected = {guide, *source_free.groupby(["features", "k"], sort=False).first()["method"]}
        test_rows, scores, all_scores = [], [], []
        episodes = pd.concat([development, test], ignore_index=True)
        for name in comparison.loc[comparison["method"].isin(selected), "method"]:
            scored, minimum_size = predict(development, episodes, *configurations[name])
            scored = scored.assign(method=name, split=np.where(scored[KEY].isin(test[KEY]), "test", "development"))
            all_scores.append(scored)
            predicted = scored[scored["split"].eq("test")]
            test_rows.append(predicted.assign(method=name))
            gain_low, gain_high = bootstrap_improvement(predicted)
            scores.append({"method": name, "minimum_development_cluster_size": minimum_size,
                           "test_grades_used": predicted["grade"].nunique(),
                           "test_mae_improvement_95_low": gain_low, "test_mae_improvement_95_high": gain_high,
                           **{f"test_{metric}": value for metric, value in metrics(predicted).items()},
                           **{f"test_{metric}": value for metric, value in score_sensitivity(predicted, development).items()}})

    output = CLUSTERING_RESULTS / "placement_quality"
    output.mkdir(exist_ok=True)
    comparison = comparison.merge(pd.DataFrame(scores), on="method", how="left").assign(selected=lambda x: x.method.eq(best))
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.concat(test_rows, ignore_index=True).to_csv(output / "test_assignments.csv", index=False)
    all_scored = pd.concat(all_scores, ignore_index=True)
    assert not all_scored.duplicated(["method", KEY]).any() and all_scored[SCORE].between(0, 100).all()
    all_scored.to_csv(output / "episode_scores.csv", index=False)
    profiles = all_scored.groupby(["method", "split", "domain", "grade"]).agg(
        episodes=(KEY, "size"), assigned_score=("cluster_motion_score", "first"),
        observed_median=(SCORE, "median"), observed_min=(SCORE, "min"), observed_max=(SCORE, "max"),
        arm_median=("arm_motion_score", "median"), wrist_tilt_median=("wrist_tilt_motion_score", "median"),
    )
    profiles.to_csv(output / "score_profiles.csv")
    print(comparison.loc[comparison["test_macro_mae"].notna(),
                         ["method", "cv_macro_mae", "cv_macro_baseline_mae", "test_macro_mae",
                          "test_macro_baseline_mae", "test_real_mae", "test_sim_mae", "test_macro_rho"]].to_string(index=False))
    print(f"Selected on development, using no source at assignment: {best}")


if __name__ == "__main__":
    main()
