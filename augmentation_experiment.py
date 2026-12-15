"""Compare augmentation on the existing original-only validation and test splits."""

import argparse
import pickle
from functools import cache

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from classify import (
    CV_REPEATS, CV_SPLITS, PCA_COMPONENTS, fit_projection, fit_svm, metrics,
    predict_episodes, strata, tune_svm,
)
from preprocess import (
    ACTIVE, CLASSIFICATION_FEATURES, CLASSIFICATION_RESULTS, DOMAIN, GRASP, GROUPS,
    ID, KEY, LABEL, LABELS, META, PREPROCESSING_RESULTS, RELEASE, SEED, SOURCE,
    episode_path, extract_features, read_episode, read_test,
)


OUTPUT = CLASSIFICATION_RESULTS / "augmentation"
PROTECT_SECONDS = .35
BLEND_FRACTIONS = (.10, .05, .075, .025)
CONDITIONS = ("original", "duplicate", "augmented")


def phase_progress(time, grasp, release):
    return np.interp(time, time[[0, grasp, release, -1]], [0., 1., 2., 3.])


def resample(progress, source_progress, values):
    return np.column_stack([np.interp(progress, source_progress, joint) for joint in values.T])


def blend_success(frames, row, progress, other_frames, other_progress, variant):
    arm = GROUPS[row[ACTIVE]]["arm"]
    time = frames["timestamp"].to_numpy()
    start = time[row[GRASP]] + PROTECT_SECONDS
    end = time[row[RELEASE]] - PROTECT_SECONDS
    interior = (time > start) & (time < end)
    if interior.sum() < 3:
        return None

    angles = frames[arm].to_numpy()
    donor = resample(progress[interior], other_progress, other_frames[arm].to_numpy())
    weights = BLEND_FRACTIONS[0] * np.sin(np.pi * (time[interior] - start) / (end - start)) ** 2
    delta = weights[:, None] * (donor - angles[interior])
    # shortcut: per-joint excursion caps approximate sensitivity, replace with calibrated hand pose limits.
    caps = np.ptp(angles, axis=0) * np.array([.02, .02, .02, .05, .05, .05, .05])
    delta[:, caps == 0] = 0.
    relative_change = np.divide(np.abs(delta), caps, out=np.zeros_like(delta), where=caps > 0)
    delta /= max(1., relative_change.max())
    delta *= BLEND_FRACTIONS[variant] / BLEND_FRACTIONS[0]
    if np.max(np.abs(delta)) < 1e-6:
        return None

    adjusted = angles.copy()
    adjusted[interior] += delta
    dt = np.diff(time)[:, None]
    dt_center = (dt[:-1] + dt[1:]) / 2
    original_speed = np.diff(angles, axis=0) / dt
    adjusted_speed = np.diff(adjusted, axis=0) / dt
    original_accel = np.diff(original_speed, axis=0) / dt_center
    adjusted_accel = np.diff(adjusted_speed, axis=0) / dt_center
    for original, modified in ((original_speed, adjusted_speed), (original_accel, adjusted_accel)):
        if (np.abs(modified).max(axis=0) > 1.10 * np.abs(original).max(axis=0) + 1e-8).any():
            return None

    blended = frames.copy()
    blended[arm] = adjusted
    assert blended.loc[~interior].equals(frames.loc[~interior])
    return blended


def resample_failure(frames, row, variant):
    time = frames["timestamp"].to_numpy()
    observations = [column for column in frames if column.startswith("observation.state.")]
    values = frames[observations].to_numpy()
    keep = np.ones(len(frames), dtype=bool)
    if row[DOMAIN] == "sim":
        drift = np.max(np.abs(values - values[0]), axis=1)
        idle_end = np.flatnonzero(drift > .001)
        idle_frames = int(idle_end[0]) if len(idle_end) else row[GRASP]
        limit = min(idle_frames // 2, row[GRASP] - 2)
        cuts = [count for count in (2, 1, 3, 4) if count <= limit]
        if variant >= len(cuts):
            return None, None
        keep[:cuts[variant]] = False
        method = "trim_initial_idle"
    else:
        early = (time[1:-1] <= min(time[0] + .35, time[row[GRASP]] - PROTECT_SECONDS))
        before, after = time[1:-1] - time[:-2], time[2:] - time[1:-1]
        fraction = (before / (before + after))[:, None]
        linear = values[:-2] + fraction * (values[2:] - values[:-2])
        error = np.max(np.abs(values[1:-1] - linear), axis=1)
        options = np.flatnonzero(early & (error <= .005))
        if variant >= len(options):
            return None, None
        by_error = np.argsort(error[options], kind="stable")
        keep[1 + options[by_error[variant]]] = False
        method = "thin_initial_sampling"

    assert keep[row[GRASP]:].all()
    result = frames.loc[keep].reset_index(drop=True)
    assert np.array_equal(result[observations].to_numpy(), values[keep])
    result["timestamp"] -= result["timestamp"].iat[0]
    return result, method


def build_augmentation(originals, fraction):
    rows = originals.set_index(KEY).to_dict("index")
    frames = {key: read_episode(episode_path(row), row[DOMAIN]) for key, row in rows.items()}
    progress, shapes = {}, {}
    for key, row in rows.items():
        assert frames[key][ID].iat[0] == row[ID]
        if row[LABEL] == "success":
            time = frames[key]["timestamp"].to_numpy()
            progress[key] = phase_progress(time, row[GRASP], row[RELEASE])
            groups = GROUPS[row[ACTIVE]]
            shapes[key] = resample(np.linspace(0., 3., 61), progress[key],
                                   frames[key][groups["arm"] + groups["hand"]].to_numpy())

    @cache
    def candidate(key, donor_key, variant):
        row, source = rows[key], frames[key]
        if donor_key is None:
            modified, method = resample_failure(source, row, variant)
        else:
            modified = blend_success(source, row, progress[key], frames[donor_key], progress[donor_key],
                                     variant)
            method = "carry_interpolation"
        if modified is None:
            return None

        features = extract_features(modified)
        # The saved frame numbers must still point to the same observed hand events after thinning.
        events_match = all(modified["frame_index"].iat[features[event]] == row[event]
                           for event in (GRASP, RELEASE))
        if features[ACTIVE] != row[ACTIVE] or not events_match:
            return None
        if not np.isfinite([features[column] for column in CLASSIFICATION_FEATURES]).all():
            return None
        if np.allclose([features[column] for column in CLASSIFICATION_FEATURES],
                       [row[column] for column in CLASSIFICATION_FEATURES]):
            return None
        modified["frame_index"] = np.arange(len(modified))
        suffix = "aug" if variant == 0 else f"aug{variant + 1}"
        key_aug = f"{key}:{suffix}"
        record = {**row, **features, KEY: key_aug, SOURCE: f"{key_aug.replace(':', '_')}.csv",
                  "anchor_key": key, "donor_key": donor_key, "method": method}
        return record, modified

    @cache
    def select(keys):
        subsets = originals.set_index(KEY, drop=False).loc[list(keys)].sample(frac=1, random_state=SEED)
        chosen = []
        for _, domain_episodes in subsets.groupby(DOMAIN):
            by_label = {label: [] for label in LABELS}
            for key, row in domain_episodes.iterrows():
                if row[LABEL] == "fail":
                    donors = [None]
                else:
                    peers = domain_episodes.loc[(domain_episodes[LABEL] == row[LABEL])
                                                 & (domain_episodes[ACTIVE] == row[ACTIVE])].index
                    scale = np.maximum(np.ptp(shapes[key], axis=0), .05)
                    distances = [(np.sqrt(np.mean(((shapes[key] - shapes[peer]) / scale) ** 2)), peer)
                                 for peer in peers if peer != key]
                    donors = [peer for distance, peer in sorted(distances) if distance <= .5]
                for variant in range(len(BLEND_FRACTIONS) if fraction > 1 else 1):
                    proposal = next((sample for donor in donors
                                     if (sample := candidate(key, donor, variant)) is not None), None)
                    if proposal is not None:
                        by_label[row[LABEL]].append((variant, proposal))

            # Prefer one variant per anchor before assigning the next variant.
            for proposals in by_label.values():
                proposals.sort(key=lambda item: item[0])

            size = len(domain_episodes)
            originals_success = domain_episodes[LABEL].eq("success").sum()
            for total in range(round(size * fraction), 1, -1):
                success = round(total * originals_success / size)
                failure = total - success
                if 0 < success <= len(by_label["success"]) and 0 < failure <= len(by_label["fail"]):
                    chosen.extend(proposal for _, proposal in by_label["success"][:success])
                    chosen.extend(proposal for _, proposal in by_label["fail"][:failure])
                    assert abs(success - total * originals_success / size) <= .5
                    break

        for record, _ in chosen:
            assert record["anchor_key"] in keys
            assert record["donor_key"] is None or record["donor_key"] in keys
        assert len({record[KEY] for record, _ in chosen}) == len(chosen)
        if fraction == 2 and len(chosen) != 2 * len(keys):
            raise ValueError(f"Needed {2 * len(keys)} passing variants, found {len(chosen)}")
        return chosen

    return select


def training_rows(train, condition, select):
    if condition == "original":
        return train
    records = [record for record, _ in select(tuple(train[KEY]))]
    if not records:
        return train
    if condition == "duplicate":
        copies = train.set_index(KEY, drop=False).loc[[record["anchor_key"] for record in records]]
    else:
        copies = pd.DataFrame(records)[train.columns]
    return pd.concat([train, copies], ignore_index=True)


def fit_condition(train, condition, select):
    def prepare_training(part):
        return training_rows(part, condition, select)

    parameters = tune_svm(train, PCA_COMPONENTS,
                          None if condition == "original" else prepare_training)
    prepared = prepare_training(train)
    scaler, pca, values = fit_projection(prepared, PCA_COMPONENTS)
    model = fit_svm(values, prepared[LABEL], parameters)
    majority = train.groupby(DOMAIN)[LABEL].agg(lambda labels: labels.mode().iat[0]).to_dict()
    return {"estimator": model, "scaler": scaler, "pca": pca, "parameters": parameters,
            "development_ids": train[KEY].tolist(), "majority_labels": majority}


def evaluate(saved, episodes, condition, split, repeat):
    predictions = predict_episodes(saved["estimator"], saved["scaler"], saved["pca"], episodes)
    assert set(saved["development_ids"]).isdisjoint(predictions[KEY])
    return predictions.assign(condition=condition, split=split, repeat=repeat,
                              majority_prediction=episodes[DOMAIN].map(saved["majority_labels"]),
                              **saved["parameters"])


def summarize(predictions):
    rows = []
    for (split, condition, repeat), subset in predictions.groupby(["split", "condition", "repeat"]):
        assert subset[KEY].is_unique
        assert len(subset) == (72 if split == "validation" else 19)
        for domain, group in [("all", subset), *subset.groupby(DOMAIN)]:
            majority = metrics(group.assign(prediction=group["majority_prediction"]))
            rows.append({"split": split, "condition": condition, "domain": domain, "repeat": repeat,
                         **metrics(group), "majority_accuracy": majority["accuracy"],
                         "majority_balanced_accuracy": majority["balanced_accuracy"]})
    repeats = pd.DataFrame(rows)
    groups = repeats.groupby(["split", "condition", "domain"], sort=False)
    summary = groups.mean(numeric_only=True).drop(columns="repeat")
    return summary.assign(accuracy_sd=groups["accuracy"].std(ddof=0)).reset_index()


def main(percent=25):
    output_dir = OUTPUT if percent == 25 else OUTPUT.with_name(f"augmentation_{percent}pct")
    assert np.allclose(phase_progress(np.array([0., 1., 2., 4., 5., 7.]), 2, 4),
                       [0., .5, 1., 1 + 2/3, 2., 3.])
    originals = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")[META + CLASSIFICATION_FEATURES]
    assert originals[KEY].is_unique
    select = build_augmentation(originals, percent / 100)
    splitter = RepeatedStratifiedKFold(n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=SEED)
    predictions, fold_counts = [], []
    for fold, (train_indices, valid_indices) in enumerate(splitter.split(originals, strata(originals))):
        train, validation = originals.iloc[train_indices], originals.iloc[valid_indices]
        chosen = select(tuple(train[KEY]))
        assert all(record["anchor_key"] not in set(validation[KEY]) and
                   record["donor_key"] not in set(validation[KEY]) for record, _ in chosen)
        fold_counts.append(len(chosen))
        for condition in CONDITIONS:
            saved = fit_condition(train, condition, select)
            predictions.append(evaluate(saved, validation, condition, "validation", fold // CV_SPLITS + 1))
    print(f"Validation folds complete. Synthetic rows per outer training fold: {min(fold_counts)}–{max(fold_counts)}",
          flush=True)

    final_models = {condition: fit_condition(originals, condition, select) for condition in CONDITIONS}
    synthetic = select(tuple(originals[KEY]))
    assert {record["method"] for record, _ in synthetic} == {
        "carry_interpolation", "trim_initial_idle", "thin_initial_sampling",
    }
    test = read_test(originals[KEY].tolist())
    for condition, saved in final_models.items():
        predictions.append(evaluate(saved, test, condition, "test", 0))
    predictions = pd.concat(predictions, ignore_index=True)
    summary = summarize(predictions)

    trajectories = output_dir / "synthetic_trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    for record, frames in synthetic:
        frames.to_csv(trajectories / record[SOURCE], index=False)
    features = pd.DataFrame([record for record, _ in synthetic])
    features[META + ["anchor_key", "donor_key", "method"] + CLASSIFICATION_FEATURES].to_csv(
        output_dir / "synthetic_features.csv", index=False)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    summary.to_csv(output_dir / "comparison.csv", index=False)
    with (output_dir / "augmented_model.pkl").open("wb") as output:
        pickle.dump(final_models["augmented"], output)
    print(features.groupby([DOMAIN, LABEL, "method"]).size().to_string())
    print(summary[["split", "condition", "domain", "accuracy", "balanced_accuracy", "fail_as_success"]]
          .to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--percent", type=int, default=25, help="target synthetic rows per 100 originals")
    args = parser.parse_args()
    if not 1 <= args.percent <= 200:
        parser.error("--percent must be between 1 and 200")
    main(args.percent)
