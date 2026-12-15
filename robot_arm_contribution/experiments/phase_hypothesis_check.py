"""Compare shared grasp/carry/place hypotheses without selecting on the scored fold."""
import os
import sys
from collections import Counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO


# Each term is oriented so that a greater value represents the proposed risk.
COMBINATIONS = {
    "grasp_hold_instability": ("mean", ("grasp_settle_motion", "carry_grip_loss", "carry_grip_variation")),
    "regrasp_during_transfer": ("mean", ("grasp_grip_reversal", "carry_grip_loss", "extra_openings")),
    "carry_wrist_and_grip": ("mean", ("carry_wrist_backtrack", "carry_grip_variation")),
    "carry_orientation_and_grip": ("mean", ("wrist_tilt_displacement", "carry_grip_loss")),
    "carry_to_open_wrist": ("mean", ("wrist_no_slowdown", "release_wrist_opening_overlap")),
    "carry_to_open_arm": ("mean", ("arm_no_slowdown", "release_arm_opening_overlap")),
    "tilt_at_release": ("mean", ("wrist_tilt_displacement", "release_tilt_relative_speed")),
    "move_through_release": ("mean", ("release_wrist_opening_overlap", "release_arm_opening_overlap", "post_release_motion")),
    "one_bad_phase": ("max", ("grasp_settle_motion", "carry_grip_loss", "wrist_no_slowdown")),
    "two_unstable_phases": ("middle", ("grasp_settle_motion", "carry_grip_loss", "wrist_no_slowdown")),
    "grasp_carry_release": ("mean", ("grasp_settle_motion", "carry_grip_loss", "wrist_no_slowdown")),
    "grip_loss_and_moving_release": ("min", ("carry_grip_loss", "release_wrist_opening_overlap")),
    "uneven_fingers_from_grasp_to_carry": ("mean", ("grasp_finger_disagreement", "carry_finger_disagreement")),
    "uneven_fingers_at_both_events": ("mean", ("grasp_finger_disagreement", "opening_finger_disagreement")),
    "wrist_corrections_from_carry_to_place": ("mean", ("carry_wrist_backtrack", "placement_wrist_backtrack")),
    "multiple_direction_corrections": ("middle", ("grasp_wrist_backtrack", "carry_wrist_backtrack", "placement_wrist_backtrack")),
    "synchronized_hold_and_release": ("max", ("carry_finger_disagreement", "opening_finger_disagreement", "release_travel_share")),
    "grasp_return_and_place": ("mean", ("grasp_wrist_backtrack", "wrist_tilt_displacement", "release_travel_share")),
    "hold_loss_and_early_retraction": ("min", ("carry_grip_loss", "release_travel_share")),
}
BASE = list(dict.fromkeys(name for _, terms in COMBINATIONS.values() for name in terms))
DOMAINS = ("real", "sim")
STAGES = {
    "grasp": ("grasp_settle_motion", "grasp_grip_reversal", "grasp_finger_disagreement", "grasp_wrist_backtrack"),
    "carry": ("carry_grip_loss", "carry_grip_variation", "extra_openings", "carry_wrist_backtrack", "carry_finger_disagreement"),
    "place": ("wrist_tilt_displacement", "wrist_no_slowdown", "arm_no_slowdown", "post_release_motion",
              "release_wrist_opening_overlap", "release_arm_opening_overlap", "release_tilt_relative_speed",
              "opening_finger_disagreement", "placement_wrist_backtrack", "release_travel_share"),
}


def angular_rate(time, angles, begin, end):
    grid = np.linspace(begin, end, 17)
    sampled = np.column_stack([np.interp(grid, time, joint) for joint in angles.T])
    return np.abs(np.diff(sampled, axis=0)).sum(axis=0) / max(end - begin, .08)


def bounded_ratio(first, second):
    return first / (first + second) if first + second > 1e-10 else .5


def backtrack(time, angles, begin, end):
    endpoints = np.array([[np.interp(moment, time, joint) for joint in angles.T] for moment in (begin, end)])
    path = angular_rate(time, angles, begin, end).sum() * max(end - begin, .08)
    return max(0., 1 - np.abs(endpoints[1] - endpoints[0]).sum() / path) if path > 1e-8 else 0.


def finger_disagreement(t, fingers, begin, end):
    grid = np.linspace(begin, end, 17)
    samples = np.column_stack([np.interp(grid, t, channel) for channel in fingers.T])
    return samples.std(axis=1).mean()


def raw_phase_features(pre, row, alternate):
    frame = pre.read_episode(pre.episode_path(row), row[pre.DOMAIN])
    channels = pre.GROUPS[row[pre.ACTIVE]]
    t = frame.timestamp.to_numpy().copy()
    t -= t[0]
    angles = frame[channels["arm"]].to_numpy()
    fingers = frame[channels["hand"]].to_numpy()
    grip = fingers.mean(axis=1)
    low, high = np.quantile(fingers, [.05, .95], axis=0)
    fingers = np.clip((fingers - low) / np.maximum(high - low, .01), 0., 1.)
    g, release, closure = pre.grip_boundaries(grip)
    grasp, opening = t[g], t[release]
    if alternate:
        opening = float(np.clip(row["placement_time"], t[g + 2], t[-2]))
    carry = opening - grasp
    begin, end = grasp + carry * np.array([.20, .75])
    near_opening = opening - min(.30, .40 * carry)
    near_grasp = grasp + min(.30, .25 * carry)
    approach_grasp = max(0., grasp - .30)
    after_opening = min(t[-1], opening + .45)
    carry_motion = angular_rate(t, angles, begin, end)
    grasp_motion = angular_rate(t, angles, grasp, near_grasp)
    placing = angular_rate(t, angles, near_opening, opening)
    recovery = angular_rate(t, angles, opening, after_opening)
    grip_carry = np.interp(np.linspace(begin, end, 17), t, closure)
    grip_near_grasp = np.interp(np.linspace(grasp, near_grasp, 9), t, closure)
    carry_wrist = angles[:, 4:]
    tilt_points = np.array([[np.interp(moment, t, joint) for joint in angles[:, 4:6].T]
                            for moment in (grasp, opening)])
    tilt_span = np.maximum(np.diff(np.quantile(angles[:, 4:6], [.05, .95], axis=0), axis=0)[0], .08)
    return {
        "grasp_settle_motion": bounded_ratio(grasp_motion[:4].mean(), carry_motion[:4].mean()),
        "grasp_grip_reversal": np.maximum(-np.diff(grip_near_grasp), 0).sum(),
        "carry_grip_loss": max(0., grip_near_grasp[0] - np.quantile(grip_carry, .15)),
        "carry_grip_variation": np.std(grip_carry),
        "extra_openings": max(0, row.opening_episodes - 1),
        "carry_wrist_backtrack": backtrack(t, carry_wrist, begin, end),
        "wrist_tilt_displacement": np.mean(np.abs(tilt_points[1] - tilt_points[0]) / tilt_span),
        "wrist_no_slowdown": bounded_ratio(placing[4:].mean(), carry_motion[4:].mean()),
        "arm_no_slowdown": bounded_ratio(placing[:4].mean(), carry_motion[:4].mean()),
        "post_release_motion": bounded_ratio(recovery.mean(), carry_motion.mean()),
        "release_wrist_opening_overlap": row.release_wrist_opening_overlap,
        "release_arm_opening_overlap": row.release_arm_opening_overlap,
        "release_tilt_relative_speed": row.release_tilt_relative_speed,
        "grasp_finger_disagreement": finger_disagreement(t, fingers, approach_grasp, near_grasp),
        "carry_finger_disagreement": finger_disagreement(t, fingers, begin, end),
        "opening_finger_disagreement": finger_disagreement(t, fingers, near_opening, after_opening),
        "grasp_wrist_backtrack": backtrack(t, carry_wrist, approach_grasp, near_grasp),
        "placement_wrist_backtrack": backtrack(t, carry_wrist, near_opening, after_opening),
        "release_travel_share": bounded_ratio(recovery[:4].sum() * max(after_opening - opening, .08),
                                               carry_motion[:4].sum() * max(end - begin, .08)),
    }


def quantile_fit(values):
    return [(unique, (rankdata(column)[indices] - .5) / len(column))
            for column in values.T for unique, indices in [np.unique(column, return_index=True)]]


def rank_features(value, mapping):
    return pd.DataFrame({name: np.interp(values, unique, scores, left=0., right=1.)
                         for name, values, (unique, scores) in zip(BASE, value.T, mapping)})


def combine(ranks):
    combined = {}
    for name, (method, terms) in COMBINATIONS.items():
        scores = ranks[list(terms)].to_numpy()
        if method == "middle":
            combined[name] = np.median(scores, axis=1)
        else:
            combined[name] = getattr(scores, method)(axis=1)
    return pd.DataFrame(combined)


def auc(ranks, failed):
    n = np.count_nonzero(failed)
    return (ranks[failed].sum(axis=0) - n * (n + 1) / 2) / (n * (len(failed) - n))


def evidence(scores, part):
    arrays = []
    for domain in DOMAINS:
        mask = part.domain.eq(domain).to_numpy()
        arrays.append((rankdata(np.round(scores.to_numpy()[mask], 12), axis=0), part.label.eq("fail").to_numpy()[mask]))
    return arrays


def rank_hypotheses(scores, part):
    table = pd.DataFrame({domain: auc(*pair) for domain, pair in zip(DOMAINS, evidence(scores, part))}, index=scores.columns)
    return table.assign(worst=table.min(axis=1)).sort_values("worst", ascending=False, kind="stable")


def predictions(data, x, train, test):
    tr, te = data.iloc[train], data.iloc[test]
    mapping = quantile_fit(x[train])
    fit_input, test_input = rank_features(x[train], mapping), rank_features(x[test], mapping)
    fit_scores, test_scores = combine(fit_input), combine(test_input)
    ranked = rank_hypotheses(fit_scores, tr)
    top = ranked.index[ranked.worst.ge(.55)].tolist()[:3] or [ranked.index[0]]
    for name, names in (("shared_one", top[:1]), ("shared_three", top), ("all_phase", list(COMBINATIONS))):
        clf = LogisticRegression(C=1, max_iter=500).fit(fit_scores[names], tr.label)
        yield name, clf.predict(test_scores[names]), ";".join(names), ""
    for phase, columns in {**STAGES, "all_stages": BASE}.items():
        names = list(columns)
        clf = LogisticRegression(C=1, max_iter=500).fit(fit_input[names], tr.label)
        yield f"learned_{phase}", clf.predict(test_input[names]), ";".join(names), ""
    clf = SVC(C=1, gamma="scale").fit(fit_input, tr.label)
    yield "phase_rbf", clf.predict(test_input), ";".join(BASE), ""
    for name, size, extra in (("tree_5", 5, None), ("tree_10", 10, None),
                              ("tree_plus_shared", 5, fit_scores[top]), ("tree_plus_shared_10", 10, fit_scores[top]),
                              ("tree_plus_grasp", 5, fit_input[list(STAGES["grasp"])]),
                              ("tree_plus_grasp_10", 10, fit_input[list(STAGES["grasp"])])):
        train_frame, test_frame = tr[TEMPO].reset_index(drop=True), te[TEMPO].reset_index(drop=True)
        extra_names = []
        if extra is not None:
            extra_names = list(extra.columns)
            test_extra = test_scores[extra_names] if name.startswith("tree_plus_shared") else test_input[extra_names]
            train_frame = pd.concat([train_frame, extra], axis=1)
            test_frame = pd.concat([test_frame, test_extra], axis=1)
        clf = DecisionTreeClassifier(max_depth=2, min_samples_leaf=size, random_state=42).fit(train_frame, tr.label)
        names = train_frame.columns[np.unique(clf.tree_.feature[clf.tree_.feature >= 0])].tolist()
        yield name, clf.predict(test_frame), ";".join(extra_names), ";".join(names)


def directional_screen(data, features, split, prefix):
    dev, ref = data.iloc[:split], data.iloc[split:]
    transform = quantile_fit(features[:split])
    fit_scores = combine(rank_features(features[:split], transform))
    test_scores = combine(rank_features(features[split:], transform))
    ranking = rank_hypotheses(fit_scores, dev)
    reference = rank_hypotheses(test_scores, ref)
    rng = np.random.default_rng(4550)
    order = list(fit_scores)
    for domain, (ranks, labels) in zip(DOMAINS, evidence(fit_scores, dev)):
        simulated = np.array([auc(ranks, rng.permutation(labels)) for _ in range(3999)])
        observed = ranking.loc[order, domain].to_numpy()
        p = (1 + (simulated >= observed - 1e-12).sum(axis=0)) / (1 + len(simulated))
        ranking[f"p_{domain}"] = pd.Series(p, index=order)
        ranking[f"reference_{domain}"] = reference[domain]
        for label in ("fail", "success"):
            values = fit_scores.loc[dev.domain.eq(domain).to_numpy() & dev.label.eq(label).to_numpy()]
            ranking[f"median_{domain}_{label}"] = values.median()
    ranking["p_both_adjusted"] = (ranking[["p_real", "p_sim"]].max(axis=1) * len(order)).clip(upper=1)
    ranking.rename_axis("hypothesis").to_csv(OUT / f"phase_hypotheses_{prefix}.csv")
    print(prefix, "screen", ranking.round(3).to_string(), sep="\n", flush=True)


def benchmark(data, array, split, prefix, resplit):
    rows = []
    dev, ref = np.arange(split), np.arange(split, len(data))
    strata = data.iloc[dev].domain + "/" + data.iloc[dev].label
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=6244)
    selections = Counter()
    for k, (train, test) in enumerate(cv.split(dev, strata)):
        for name, pred, features, nodes in predictions(data, array, train, test):
            rows.extend(dict(stage="development", repeat=k // 5, model=name, index=index, pred=label)
                        for index, label in zip(test, pred))
            if name == "shared_one":
                selections[features] += 1
    dev_preds = pd.DataFrame(rows)
    assert dev_preds.groupby(["repeat", "model"]).index.nunique().eq(split).all()
    output = [dict(stage="development", repeat=repeat, model=name,
                   **metrics(data, group.index.to_numpy(), group.pred.to_numpy()))
              for (repeat, name), group in dev_preds.set_index("index").groupby(["repeat", "model"])]

    def evaluate(stage, repeat, train, test):
        assert not np.intersect1d(train, test).size
        for name, pred, features, nodes in predictions(data, array, train, test):
            output.append(dict(stage=stage, repeat=repeat, model=name, selected=features, split_features=nodes,
                               **metrics(data, test, pred)))

    evaluate("reference", 42, dev, ref)
    if resplit:
        history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
        for split in history.itertuples():
            if split.seed != 42:
                test = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
                evaluate("resplits", split.seed, np.flatnonzero(~test), np.flatnonzero(test))
    scores = pd.DataFrame(output)
    scores.to_csv(OUT / f"phase_hypothesis_models_{prefix}.csv", index=False)
    print(prefix, "selection", dict(selections), flush=True)
    print(scores.groupby(["stage", "model"])[["accuracy", "domain_balanced", "real_balanced", "sim_balanced", "fail_correct"]]
          .mean().round(4).to_string(), flush=True)


def main():
    sys.path.insert(0, str(SOURCE))
    import preprocess as pre

    paths = SOURCE / "results/preprocessing"
    dev = pd.read_csv(paths / "features.csv")
    ref = pd.read_csv(paths / "test_features.csv")
    data = pd.concat([dev, ref], ignore_index=True)
    assert data.episode_key.is_unique
    for name, alternate in (("first_opening", False), ("placement_event", True)):
        derived = pd.DataFrame([raw_phase_features(pre, row, alternate) for _, row in data.iterrows()])
        base = derived[BASE].to_numpy()
        assert np.isfinite(base).all()
        derived.assign(episode_key=data.episode_key).to_csv(OUT / f"phase_hypothesis_inputs_{name}.csv", index=False)
        directional_screen(data, base, len(dev), name)
        benchmark(data, base, len(dev), name, resplit=not alternate)


if __name__ == "__main__":
    main()
