"""Use only CSV-derived release signals to classify episodes after video review."""
import os
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO

POSE = ["tilt_from_hold", "tilt_from_grasp", "pose_variation_during_open"]
MOTION = ["pre_wrist_motion", "pre_arm_motion", "wrist_during_open", "arm_during_open", "stationarity_lag"]
HAND = ["opening_rate", "finger_opening_spread"]
FEATURES = POSE + MOTION + HAND
ANCHORS = ("first_csv", "placement_csv", "sustained_csv", "video_aligned")


def last_complete_opening(t, closure, grasp, fallback):
    time = np.linspace(t[0], t[-1], max(3, int(t[-1] * 15) + 1))
    levels = gaussian_filter1d(np.interp(time, t, closure), .8, mode="nearest")
    crosses = np.flatnonzero((levels[:-1] >= .63) & (levels[1:] < .63)) + 1
    candidates = []
    for i in crosses:
        at = time[i]
        before = np.interp(at - np.array([.2, .35, .5]), time, levels)
        after = np.interp(at + np.array([.2, .4, .6]), time, levels)
        if at > grasp + .35 and np.median(before) >= .76 and np.median(after) <= .57:
            candidates.append(at)
    return candidates[-1] if candidates else fallback


def window(t, values, start, end, n=13):
    grid = np.linspace(np.clip(start, 0, t[-1]), np.clip(end, 0, t[-1]), n)
    return np.column_stack([np.interp(grid, t, channel) for channel in values.T])


def positive_magnitude_change(values):
    return np.abs(np.diff(values, axis=0)).sum(axis=0).mean()


def derive(t, arm, fingers, closure, grasp, at):
    span = np.maximum(np.ptp(np.quantile(arm, [.05, .95], axis=0), axis=0), .08)
    scaled = (arm - arm[0]) / span
    held_start = grasp + .25 * (at - grasp)
    held_end = grasp + .70 * (at - grasp)
    held = window(t, scaled, held_start, held_end)
    at_grasp = window(t, scaled, grasp, grasp + .12).mean(axis=0)
    before = window(t, scaled, at - .42, at)
    approach = window(t, scaled, at - .84, at - .42)
    around = window(t, scaled, at - .30, at + .30)
    hand = window(t, closure[:, None], at - .30, at + .30).ravel()
    hand_drop = np.maximum(0., -np.diff(hand))
    finger_window = window(t, fingers, at - .30, at + .30)
    finger_drop = np.maximum(0., -np.diff(finger_window, axis=0))
    total_drop = finger_drop.sum(axis=0)
    ordered = total_drop >= .12
    if np.count_nonzero(ordered) > 1:
        first_time = (np.arange(len(hand_drop)) @ finger_drop[:, ordered]) / total_drop[ordered]
        opening_spread = first_time.std() * .05
    else:
        opening_spread = 0.
    wrist_before = positive_magnitude_change(before[:, 4:])
    arm_before = positive_magnitude_change(before[:, :4])
    wrist_approach = positive_magnitude_change(approach[:, 4:])
    arm_approach = positive_magnitude_change(approach[:, :4])
    speed = np.abs(np.diff(before[:, 4:], axis=0)).mean(axis=1)
    return dict(
        tilt_from_hold=np.abs(before[-1, 4:6] - np.median(held[:, 4:6], axis=0)).mean(),
        tilt_from_grasp=np.abs(before[-1, 4:6] - at_grasp[4:6]).mean(),
        pose_variation_during_open=np.ptp(around[:, 4:6], axis=0).mean(),
        pre_wrist_motion=wrist_before / (wrist_before + wrist_approach + .01),
        pre_arm_motion=arm_before / (arm_before + arm_approach + .01),
        wrist_during_open=np.average(np.abs(np.diff(around[:, 4:], axis=0)).mean(axis=1), weights=hand_drop + 1e-4),
        arm_during_open=np.average(np.abs(np.diff(around[:, :4], axis=0)).mean(axis=1), weights=hand_drop + 1e-4),
        stationarity_lag=np.average(np.linspace(0, 1, len(speed)), weights=speed+1e-6),
        opening_rate=hand_drop.sum() / .6,
        finger_opening_spread=opening_spread,
    )


def episode_features(pre, row, video_frames):
    data = pre.read_episode(pre.episode_path(row), row.domain)
    time = data.timestamp.to_numpy() - data.timestamp.iloc[0]
    group = pre.GROUPS[row.active_side]
    arm = data[group["arm"]].to_numpy()
    fingers = data[group["hand"]].to_numpy()
    g, r, closure = pre.grip_boundaries(fingers.mean(axis=1))
    low, high = np.quantile(fingers, [.05, .95], axis=0)
    fingers = np.clip((fingers - low) / np.maximum(high - low, .03), 0., 1.)
    grasp = time[g]
    last = last_complete_opening(time, np.clip(closure, 0., 1.), grasp, time[r])
    video_at = time[list(video_frames)].mean()
    assert time[g] <= video_at <= time[-1]
    anchors = [time[r], float(row.placement_time), last, video_at]
    return [{"episode_key": row.episode_key, "anchor": name, "seconds": at,
             "frame": int(np.argmin(abs(time-at))), **derive(time, arm, fingers, closure, grasp, at)}
            for name, at in zip(ANCHORS, anchors)]


def rank_auc(values, fail):
    order = rankdata(values)
    n = sum(fail)
    return (order[fail].sum() - n*(n+1)/2) / (n*(len(fail)-n))


def screen(data, features, split):
    joined = features.merge(data[["episode_key", "domain", "label"]], on="episode_key", validate="many_to_one")
    rows = []
    for anchor in ANCHORS:
        for stage, keys in (("development", data.episode_key[:split]), ("reference", data.episode_key[split:])):
            part = joined[joined.anchor.eq(anchor) & joined.episode_key.isin(keys)]
            for domain, cases in part.groupby("domain"):
                failed = cases.label.eq("fail").to_numpy()
                for feature in FEATURES:
                    rows.append(dict(anchor=anchor, stage=stage, domain=domain, feature=feature,
                                     risk_auc=rank_auc(cases[feature].to_numpy(), failed)))
    pd.DataFrame(rows).to_csv(OUT / "video_release_signal.csv", index=False)


def predict(data, x, train, test):
    tr, te = data.iloc[train], data.iloc[test]
    y = tr.label
    for name, names in (("pose_logistic", POSE), ("motion_logistic", MOTION),
                        ("hand_logistic", HAND), ("release_logistic", FEATURES),
                        ("opening_only", ["opening_rate"])):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=400))
        guess = model.fit(x.iloc[train][names], y).predict(x.iloc[test][names])
        yield name, guess, ""
    for name, min_leaf, features in (("tree_5", 5, TEMPO), ("tree_10", 10, TEMPO),
                                      ("tree_plus_pose_10", 10, TEMPO + POSE),
                                      ("tree_plus_opening_10", 10, TEMPO + ["opening_rate"]),
                                      ("tree_plus_release_10", 10, TEMPO + FEATURES),
                                      ("tree_plus_release_5", 5, TEMPO + FEATURES)):
        tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=min_leaf, random_state=42)
        combined_tr = pd.concat([tr[TEMPO], x.iloc[train]], axis=1)
        combined_te = pd.concat([te[TEMPO], x.iloc[test]], axis=1)
        guess = tree.fit(combined_tr[features], y).predict(combined_te[features])
        used = ";".join(features[j] for j in tree.tree_.feature if j >= 0)
        yield name, guess, used


def evaluate(data, features, split):
    dev, ref = np.arange(split), np.arange(split, len(data))
    strata = (data.domain + "/" + data.label).to_numpy()[dev]
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=41120).split(dev, strata))
    history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
    rows = []
    for anchor in ANCHORS:
        x = features[features.anchor.eq(anchor)].set_index("episode_key").loc[data.episode_key, FEATURES].reset_index(drop=True)
        logs = []
        for k, (tr, te) in enumerate(cv):
            for name, predicted, _ in predict(data, x, tr, te):
                logs.extend(dict(repeat=k//5, model=name, index=index, pred=label) for index, label in zip(te, predicted))
        logs = pd.DataFrame(logs).set_index("index")
        for (repeat, name), group in logs.groupby(["repeat", "model"]):
            assert group.index.nunique() == split
            rows.append(dict(anchor=anchor, stage="development", repeat=repeat, model=name,
                             **metrics(data, group.index.to_numpy(), group.pred.to_numpy())))

        def score(stage, repeat, tr, te):
            for name, pred, used in predict(data, x, tr, te):
                rows.append(dict(anchor=anchor, stage=stage, repeat=repeat, model=name, split_features=used,
                                 **metrics(data, te, pred)))

        score("reference", 42, dev, ref)
        for record in history.itertuples():
            if record.seed == 42:
                continue
            mask = data.episode_key.isin(record.test_episode_keys.split("|")).to_numpy()
            score("resplits", record.seed, np.flatnonzero(~mask), np.flatnonzero(mask))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "video_release_model_comparison.csv", index=False)
    print(scores.groupby(["anchor", "stage", "model"])[["accuracy", "domain_balanced", "real_balanced", "sim_balanced", "fail_correct"]]
          .mean().round(4).to_string(), flush=True)


def main():
    sys.path.insert(0, str(SOURCE))
    import preprocess as pre

    p = SOURCE / "results/preprocessing"
    dev, ref = pd.read_csv(p/"features.csv"), pd.read_csv(p/"test_features.csv")
    data = pd.concat([dev, ref], ignore_index=True)
    notes = pd.read_csv(OUT / "video_failure_notes.csv")
    assert set(notes.episode_key) == set(data.loc[data.label.eq("fail"), "episode_key"])
    successes = pd.read_csv(OUT / "video_success_windows.csv")
    windows = pd.concat([notes, successes], ignore_index=True).set_index("episode_key")
    assert windows.index.is_unique and set(windows.index) == set(data.episode_key)
    video = windows[["last_held_frame", "first_separated_frame"]].astype(int)
    features = pd.DataFrame([item for _, row in data.iterrows()
                             for item in episode_features(pre, row, video.loc[row.episode_key])])
    assert len(features) == len(ANCHORS) * len(data) and np.isfinite(features[FEATURES].to_numpy()).all()
    features.to_csv(OUT / "video_release_csv_features.csv", index=False)
    audit = windows.reset_index().merge(features[["episode_key", "anchor", "seconds", "frame"]],
                                        on="episode_key", validate="one_to_many")
    audit["anchor_minus_separation_frames"] = audit.frame - audit.first_separated_frame
    audit.to_csv(OUT / "video_release_alignment_check.csv", index=False)
    screen(data, features, len(dev))
    evaluate(data, features, len(dev))


if __name__ == "__main__":
    main()
