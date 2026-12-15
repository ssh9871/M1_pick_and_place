"""Test grasp-aligned Ward clusters and their relation to placement outcomes."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from classify import strata
from motion_cluster_search import composition, fit_assign, transform
from preprocess import (
    ACTIVE, ARM, CLUSTERING_RESULTS, DOMAIN, GRASP, GROUPS, ID, KEY, LABEL, PREPROCESSING_RESULTS,
    SEED, episode_path, grip_boundaries, read_episode, read_test,
)
from review_braking_video_frames import ROOT, video_frames


OUTPUT = CLUSTERING_RESULTS / "pre_grasp"
SCRATCH = ROOT / "tmp" / "grasp_video_review"
WRIST = ARM[-3:]
RELEASE = ["release_arm_braking", "release_wrist_braking"]
DOMAINS = ("real", "sim")
SETS = {
    "absolute_arm_pose": [f"pose_{axis}" for axis in ARM],
    "absolute_wrist_pose": [f"pose_{axis}" for axis in WRIST],
    "relative_wrist_pose": [f"relative_pose_{axis}" for axis in WRIST],
    "wrist_adjustment": [f"adjustment_{axis}" for axis in WRIST],
    "pre_grasp_braking": ["arm_braking", "wrist_braking"],
    "braking_and_adjustment": ["arm_braking", "wrist_braking", *[f"adjustment_{a}" for a in WRIST]],
    "hand_closing": ["early_closure", "closing_change"],
}


def measure(row):
    frame = read_episode(episode_path(row), row[DOMAIN])
    time = frame.timestamp.to_numpy() - frame.timestamp.iloc[0]
    groups = GROUPS[row[ACTIVE]]
    angles = frame[groups["arm"]].to_numpy()
    grasp = row[GRASP]
    anchor = time[grasp]
    assert anchor >= 1.2, row[KEY]
    bins = anchor + np.array([-1.2, -.6, -.3, -.12, 0.])
    pose = np.array([np.interp(bins, time, joint) for joint in angles.T]).T
    delta = np.abs(np.diff(angles, axis=0))
    travel = np.vstack([np.zeros(len(ARM)), delta.cumsum(axis=0)])
    path = np.array([np.interp(bins, time, joint) for joint in travel.T]).T
    approach, final = (path[1] - path[0]) / .6, (path[-1] - path[2]) / .3
    normalizer = np.maximum(np.ptp(angles[:grasp+1], axis=0), 1e-8)
    features = {f"pose_{axis}": pose[-2, i] for i, axis in enumerate(ARM)}
    for i, axis in enumerate(ARM[4:], start=4):
        features[f"relative_pose_{axis}"] = abs(pose[-2, i] - pose[0, i]) / normalizer[i]
        features[f"adjustment_{axis}"] = (path[-1, i] - path[2, i]) / normalizer[i]
    for name, group in (("arm", slice(None)), ("wrist", slice(4, None))):
        first, last = approach[group].mean(), final[group].mean()
        features[f"{name}_braking"] = last / (first + last) if first + last else .5
    _, _, closure = grip_boundaries(frame[groups["hand"]].mean(axis=1).to_numpy())
    left = np.interp(bins[2], time, closure)
    features.update(early_closure=left, closing_change=closure[grasp]-left, grasp_seconds=anchor)
    return features


def fit(train, future, columns, mode):
    x, y, _ = transform(train, future, columns, mode)
    return fit_assign(x, y, "ward", 2)


def rank_candidates(dev, folds):
    results = []
    for name, mode in product(SETS, ("pooled_z", "pooled_quantile")):
        columns = SETS[name]
        _, reference, _ = fit(dev, dev, columns, mode)
        flags, stability, mix = [], [], []
        for tr, va in folds:
            train = dev.iloc[tr]
            original, assigned, _ = fit(train, dev, columns, mode)
            train_tv, _, size, train_mixed = composition(train[DOMAIN].to_numpy(), original)
            valid_tv, k, _, mixed = composition(dev.iloc[va][DOMAIN].to_numpy(), assigned[va])
            flags.append(train_mixed and size >= 5 and train_tv <= .25)
            mix.append(mixed and k == 2)
            stability.append(adjusted_rand_score(reference, assigned))
        results.append({"features": name, "scaling": mode, "cv_fit_mixed_balanced": sum(flags),
                        "cv_validation_mixed": sum(mix), "cv_refit_ari_median": np.median(stability)})
    return pd.DataFrame(results).sort_values(
        ["cv_fit_mixed_balanced", "cv_validation_mixed", "cv_refit_ari_median"], ascending=False)


def rate_gap(data, assignments):
    table = data[[DOMAIN, LABEL]].assign(cluster=assignments, successful=data[LABEL].eq("success"))
    rates = table.groupby([DOMAIN, "cluster"]).successful.mean().unstack().reindex(index=DOMAINS, columns=[0, 1])
    return rates[1] - rates[0]


def evaluate(dev, test, rows):
    results, assignments, profiles = [], [], []
    for row in rows.itertuples(index=False):
        col = SETS[row.features]
        labels, assigned, distances = fit(dev, test, col, row.scaling)
        tv, k, size, mixed = composition(test[DOMAIN].to_numpy(), assigned)
        train_gaps = rate_gap(dev, labels)
        sign = 1 if train_gaps.mean() >= 0 else -1
        test_gaps = rate_gap(test, assigned) * sign
        method = f"{row.features}/{row.scaling}"
        results.append({**row._asdict(), "method": method, "test_clusters": k, "test_min_cluster": size,
                        "test_source_tv": tv, "test_both_sources_each_cluster": mixed and k == 2,
                        "dev_higher_success_cluster": int(sign == 1),
                        **{f"test_{domain}_success_gap": test_gaps[domain] for domain in DOMAINS}})
        keys = test[[KEY, DOMAIN, LABEL, ID, "grasp_seconds"]].assign(cluster=assigned, distance=distances, method=method)
        keys["representative"] = keys.groupby([DOMAIN, "cluster"]).distance.rank(method="first").eq(1)
        assignments.append(keys)
        for split, frame, membership in (("development", dev, labels), ("test", test, assigned)):
            data = frame[[KEY, DOMAIN, LABEL, *col]].assign(cluster=membership, success=frame[LABEL].eq("success"))
            grouped = data.groupby([DOMAIN, "cluster"])
            profiles.append(grouped[col].median().assign(n=grouped.size(), success=grouped.success.sum(),
                                                         method=method, split=split).reset_index())
    return pd.DataFrame(results), pd.concat(assignments), pd.concat(profiles)


def predictions(train, future, columns, mode):
    labels, assigned, _ = fit(train, future, columns, mode)
    scaler = StandardScaler().fit(train[RELEASE])
    train_values = scaler.transform(train[RELEASE])
    future_values = scaler.transform(future[RELEASE])
    y = train[LABEL].eq("success")
    release = LogisticRegression().fit(train_values, y)
    combined = LogisticRegression().fit(np.column_stack((train_values, labels)), y)
    return release.predict_proba(future_values)[:, 1], combined.predict_proba(np.column_stack((future_values, assigned)))[:, 1]


def outcome_check(dev, test, selected, folds):
    cols = SETS[selected.features]
    by_fold = np.empty((3, len(dev), 2))
    for i, (fit_rows, valid) in enumerate(folds):
        by_fold[i // 5, valid] = np.array(predictions(dev.iloc[fit_rows], dev.iloc[valid], cols, selected.scaling)).T
    datasets = [(f"cv_repeat_{i+1}", dev, probs) for i, probs in enumerate(by_fold)]
    datasets.append(("test", test, np.array(predictions(dev, test, cols, selected.scaling)).T))
    result = []
    for split, frame, probs in datasets:
        expected = frame[LABEL].eq("success").to_numpy()
        for name, proba in zip(("release_only", "release_and_grasp_group"), probs.T, strict=True):
            mask = [frame[DOMAIN].eq(domain).to_numpy() for domain in DOMAINS]
            result.append({"split": split, "model": name, "accuracy": (expected == (proba >= .5)).mean(),
                           "domain_balanced_accuracy": np.mean([balanced_accuracy_score(expected[m], proba[m] >= .5) for m in mask]),
                           "log_loss": log_loss(expected, proba)})
    return pd.DataFrame(result)


def extract(row):
    domain, key, label, number = (row[name] for name in (DOMAIN, KEY, LABEL, ID))
    path = ROOT / "project" / "data" / domain / "video"
    if domain == "sim":
        path /= label
    path /= f"episode_{number:06}.mp4"
    frames = read_episode(episode_path(row), domain)
    time = frames.timestamp.to_numpy() - frames.timestamp.iloc[0]
    anchor = time[row[GRASP]]
    chosen = np.abs(time[:, None] - (anchor + np.array([-1.2, -.6, -.30, -.12, 0., .24]))).argmin(axis=0)
    frames_to_read = {i: f"{time[i]:.2f}s ({time[i]-anchor:+.2f}s)" for i in sorted(set(chosen))}
    crop = "iw:ih*0.74:0:ih*0.26" if domain == "real" else "iw:ih*0.66:0:ih*0.34"
    video_frames(path, SCRATCH / key.replace(":", "_"), frames_to_read, crop)


def main():
    dev = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = read_test(dev[KEY].tolist())
    enriched = [pd.concat([frame, pd.DataFrame([measure(x) for x in frame.to_dict("records")])], axis=1)
                for frame in (dev, test)]
    dev, test = enriched
    assert (len(dev), len(test)) == (72, 19)
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(dev, strata(dev)))
    with threadpool_limits(limits=1):
        ranking = rank_candidates(dev, folds)
        metrics, assignments, profiles = evaluate(dev, test, ranking)
        selected = ranking.iloc[0]
        check = outcome_check(dev, test, selected, folds)
    OUTPUT.mkdir(exist_ok=True)
    metrics.to_csv(OUTPUT / "comparison.csv", index=False)
    assignments.to_csv(OUTPUT / "test_assignments.csv", index=False)
    profiles.to_csv(OUTPUT / "cluster_profiles.csv", index=False)
    check.to_csv(OUTPUT / "outcome_check.csv", index=False)
    chosen = f"{selected.features}/{selected.scaling}"
    reps = assignments[assignments.method.eq(chosen) & assignments.representative][KEY]
    SCRATCH.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(extract, test[test[KEY].isin(reps)].to_dict("records")))
    print(metrics.round(3).to_string(index=False))
    print(profiles.query("method == @chosen").dropna(axis=1, how="all").round(3).to_string(index=False))
    print(check.round(3).to_string(index=False))
    print('Representatives', reps.tolist())


if __name__ == "__main__":
    main()
