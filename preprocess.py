# 두 출처의 관절 로그를 2차 컬럼 형식으로 맞추고, 에피소드별 특징을 계산한다.
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"
DATA = {
    "real": DATA_ROOT / "real" / "csv",
    "sim": DATA_ROOT / "sim" / "csv",
}
RESULTS = ROOT / "results"
PREPROCESSING_RESULTS = RESULTS / "preprocessing"
CLASSIFICATION_RESULTS = RESULTS / "classification"
CLUSTERING_RESULTS = RESULTS / "clustering"
SEED = 42
TEST_FRACTION = 0.2
KEY, ID, LABEL, DOMAIN, SOURCE, ACTIVE = (
    "episode_key", "episode_index", "label", "domain", "source", "active_side"
)
GRASP, RELEASE = "estimated_grasp_frame", "estimated_release_frame"
META = [KEY, ID, LABEL, DOMAIN, SOURCE, ACTIVE, GRASP, RELEASE]
LABELS = ["fail", "success"]
CSV_META = [ID, "frame_index", "index", "task_index", "timestamp"]
ARM = ("sh_p", "sh_r", "sh_y", "el_p", "wr_p", "wr_r", "wr_y")
FINGERS = ("index", "middle", "ring", "pinky")
SIDES = {"l": "left", "r": "right"}
OBSERVATION = "observation.state."
GROUPS = {
    side: {
        "arm": [f"{OBSERVATION}{side}_{joint}" for joint in ARM],
        "hand": [f"{OBSERVATION}{name}_{finger}" for finger in FINGERS],
        "wrist": [f"{OBSERVATION}{side}_{joint}" for joint in ARM if joint.startswith("wr_")],
        "wrist_tilt": [f"{OBSERVATION}{side}_{joint}" for joint in ("wr_p", "wr_r")],
    }
    for side, name in SIDES.items()
}
REAL_TO_SIM = {
    **{f"{side}_{joint}": f"{side}_{joint}" for side in SIDES for joint in ARM},
    **{f"{side}_hand_{finger}": f"{name}_{finger}"
       for side, name in SIDES.items() for finger in FINGERS},
}
REAL_THUMBS = [f"{side}_hand_thumb_{axis}" for side in SIDES for axis in ("p", "y")]
SIM_THUMBS = [f"{name}_{thumb}" for name in SIDES.values() for thumb in ("thumb", "thumb_aux")]
SCHEMAS = {
    "real": (("state.", "action."), [*REAL_TO_SIM, *REAL_THUMBS]),
    "sim": ((OBSERVATION, "action."), [*REAL_TO_SIM.values(), *SIM_THUMBS]),
}
CLASSIFICATION_FEATURES = ["duration_seconds", "grasp_time_fraction", "release_time_fraction"]
for phase in ("before_grasp", "carry", "after_release"):
    CLASSIFICATION_FEATURES.extend(
        f"{phase}_{joint}_{stat}"
        for stat in ("range", "std", "mean_abs_speed", "p95_abs_speed") for joint in ARM
    )
    CLASSIFICATION_FEATURES.extend(f"{phase}_{stat}" for stat in ("grip_mean", "grip_std", "seconds"))
CLASSIFICATION_FEATURES.extend(
    f"{stat}_{joint}" for stat in ("release_position", "release_velocity", "mean_abs_acceleration")
    for joint in ARM
)
PLACEMENT_FEATURES = [
    "release_wrist_speed_ratio", "release_grip_opening_rate", "post_release_arm_speed_ratio",
]
RELEASE_WINDOW_FEATURES = [
    "release_wrist_motion_share", "release_arm_motion_share", "pre_release_wrist_tilt_speed_ratio",
    "pre_release_opening_share",
]
RELEASE_HALF_WINDOW_S = 0.25
RELEASE_COMPARISON_WINDOW_S = 0.35
MOTION_GROUPS = {"arm": slice(None), "shoulder": slice(0, 3),
                 "elbow": slice(3, 4), "wrist": slice(4, 7), "tilt": slice(4, 6)}
QUALITY_COLUMNS = ["arm_travel_ratio", "motion_seconds", "idle_fraction",
                   "grip_span", "opening_strength", "placement_time", "opening_episodes",
                   "motion_start_seconds"]


def read_episode(path, domain):
    try:
        frames = pd.read_csv(path, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: expected numeric CSV columns") from error
    prefixes, joints = SCHEMAS[domain]
    expected = {*CSV_META, *(prefix + joint for prefix in prefixes for joint in joints)}
    columns = set(frames.columns)
    if columns != expected:
        raise ValueError(f"{path}: missing={sorted(expected - columns)}, extra={sorted(columns - expected)}")
    if len(frames) < 6 or not np.isfinite(frames.to_numpy()).all():
        raise ValueError(f"{path}: need at least six frames with finite values")
    for column in (ID, "task_index", "index"):
        values = frames[column]
        if (values < 0).any() or (values % 1 != 0).any():
            raise ValueError(f"{path}: {column} must contain nonnegative integers")
    if frames[ID].nunique() != 1 or frames["task_index"].nunique() != 1:
        raise ValueError(f"{path}: expected one episode ID and one task ID")
    if not np.array_equal(frames["frame_index"], np.arange(len(frames))):
        raise ValueError(f"{path}: frame_index must be consecutive and start at zero")
    for column in ("timestamp", "index"):
        if not (np.diff(frames[column]) > 0).all():
            raise ValueError(f"{path}: {column} must increase strictly")
    common_joints = REAL_TO_SIM if domain == "real" else REAL_TO_SIM.values()
    observations = [prefixes[0] + joint for joint in common_joints]
    canonical = [OBSERVATION + joint for joint in REAL_TO_SIM.values()]
    return frames[CSV_META + observations].set_axis(CSV_META + canonical, axis=1)


def episode_path(episode):
    return DATA[episode[DOMAIN]] / episode[LABEL] / episode[SOURCE]


def joint_travel(frames, columns):
    steps = np.abs(np.diff(frames[columns].to_numpy(), axis=0)).mean(axis=1)
    return np.r_[0., np.cumsum(steps)]


def grip_boundaries(grip):
    low, high = np.quantile(grip, [0.05, 0.95])
    closure = (grip - low) / max(high - low, 1e-8)
    closed = np.flatnonzero(closure >= 0.85)
    grasp = closed[0] if len(closed) else len(grip) // 3
    reopened = np.flatnonzero(closure[grasp + 1:] < 0.75)
    release = grasp + 1 + reopened[0] if len(reopened) else 2 * len(grip) // 3
    grasp = int(np.clip(grasp, 2, len(grip) - 4))
    release = int(np.clip(release, grasp + 2, len(grip) - 2))
    return grasp, release, closure


def active_arm_features(time, arm, grip, grasp, release):
    # 팀원 실험의 active 벡터 순서와 계산을 유지한다.
    dt = np.diff(time)
    velocity = np.diff(arm, axis=0) / dt[:, None]
    acceleration = np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None]
    duration = time[-1] - time[0]
    values = [duration, (time[grasp] - time[0]) / duration, (time[release] - time[0]) / duration]
    for start, end in ((0, grasp), (grasp, release), (release, len(time))):
        positions = arm[start:end]
        speeds = np.abs(velocity[start:end - 1])
        finger_positions = grip[start:end]
        values.extend(np.ptp(positions, axis=0))
        values.extend(positions.std(axis=0))
        values.extend(speeds.mean(axis=0))
        values.extend(np.quantile(speeds, 0.95, axis=0))
        values.extend((finger_positions.mean(), finger_positions.std(), time[end - 1] - time[start]))
    values.extend(arm[release])
    values.extend(velocity[release - 1])
    values.extend(np.abs(acceleration).mean(axis=0))
    return dict(zip(CLASSIFICATION_FEATURES, values, strict=True))


def relative_speed(time, travel, start, end):
    overall = travel[-1] / (time[-1] - time[0])
    if overall == 0:
        return 0.
    low, high = np.interp([start, end], time, travel)
    return (high - low) / ((end - start) * overall)


def placement_features(frames, groups, time, release, closure):
    at = time[release]
    before = max(time[0], at - RELEASE_HALF_WINDOW_S)
    after = min(time[-1], at + RELEASE_HALF_WINDOW_S)
    end = min(time[-1], at + 2 * RELEASE_HALF_WINDOW_S)
    left, right = np.interp([before, after], time, closure)
    return dict(zip(PLACEMENT_FEATURES, (
        relative_speed(time, joint_travel(frames, groups["wrist"]), before, after),
        max(0., left - right) / (after - before),
        relative_speed(time, joint_travel(frames, groups["arm"]), at, end),
    ), strict=True))


def part_of_motion(first, second):
    return first / (first + second) if first + second > 0 else .5


def release_window_features(frames, groups, time, release, closure):
    at = time[release]
    width = RELEASE_COMPARISON_WINDOW_S
    early, before = np.maximum(time[0], [at - 2 * width, at - width])
    after = min(time[-1], at + width)
    motion_shares = []
    for name in ("wrist", "arm"):
        travel = joint_travel(frames, groups[name])
        start, middle, end = np.interp([early, before, at], time, travel)
        approach_speed = (middle - start) / (before - early) if before > early else 0.
        release_speed = (end - middle) / (at - before)
        motion_shares.append(part_of_motion(release_speed, approach_speed) if before > early else .5)
    tilt_speed_ratio = relative_speed(time, joint_travel(frames, groups["wrist_tilt"]), before, at)
    left, middle, right = np.interp([before, at, after], time, closure)
    opening_share = part_of_motion(max(0., left - middle), max(0., middle - right))
    return dict(zip(RELEASE_WINDOW_FEATURES, (*motion_shares, tilt_speed_ratio, opening_share), strict=True))


def motion_features(time, arm, grip, closure, grasp, release, travel, other_travel):
    steps = np.abs(np.diff(arm, axis=0))
    cumulative = np.vstack([np.zeros(arm.shape[1]), steps.cumsum(axis=0)])
    activity = cumulative.mean(axis=1)
    duration = time[-1] - time[0]
    start, end = (np.interp(activity[-1] * np.array([.02, .98]), activity, time)
                  if activity[-1] > 0 else time[[0, -1]])
    extent = max(end - start, 1e-8)
    features = {}

    def sample(times, values):
        return np.column_stack([np.interp(times, time, channel) for channel in values.T])

    for family, bounds in (("elapsed", np.linspace(time[0], time[-1], 4)),
                           ("motion", np.linspace(start, end, 4))):
        amounts = np.diff(sample(bounds, cumulative), axis=0)
        for i, (phase, amount) in enumerate(zip(("early", "middle", "late"), amounts, strict=True)):
            for name in ("arm", "wrist"):
                group = MOTION_GROUPS[name]
                # Equal-duration thirds make the ratio of speeds equal to the ratio of travel.
                features[f"{family}_{phase}_{name}"] = (
                    3 * amount[group].mean() / max(amounts[:, group].sum(axis=0).mean(), 1e-8)
                )

    candidates = (time >= time[grasp] + .3) & (time <= time[-1] - .3)
    before = np.interp(time - .3, time, closure)
    after = np.interp(time + .3, time, closure)
    opening = before - after
    if candidates.any() and opening[candidates].max() >= .25:
        at = time[np.argmax(np.where(candidates, opening, -np.inf))]
    else:
        at = time[release]
    windows = np.clip(at + np.array([-1.2, -.6, -.3, 0., .3, .6, 1.2]), time[0], time[-1])
    widths = np.diff(windows)
    valid = widths >= .10
    positions = sample(windows, arm)
    path = np.diff(sample(windows, cumulative), axis=0)
    velocity = np.divide(np.diff(positions, axis=0), widths[:, None],
                         out=np.zeros_like(path), where=valid[:, None])
    speed = np.divide(path, widths[:, None], out=np.zeros_like(path), where=valid[:, None])
    closure_windows = np.interp(windows, time, closure)
    opening_delta = max(0., closure_windows[2] - closure_windows[4])
    features["release_opening_speed"] = opening_delta / max(windows[4] - windows[2], .10)
    features["carry_grip_variation"] = np.std(closure[grasp:release])
    features["carry_motion_fraction"] = part_of_motion(
        np.interp(at, time, activity) - activity[grasp], activity[grasp])
    # Hysteresis counts distinct closures and openings, including possible readjustments.
    closed = False
    openings = 0
    for value in closure:
        if value >= .85:
            closed = True
        elif value <= .55 and closed:
            openings += 1
            closed = False
    for name, group in MOTION_GROUPS.items():
        reference = max(cumulative[-1, group].mean() / extent, .01)
        approach, pre, post, recovery = speed[[0, 2, 3, 5], group].mean(axis=1)
        change = np.abs(velocity[3, group] - velocity[2, group]).mean()
        features[f"release_{name}_speed"] = pre
        features[f"release_{name}_relative_speed"] = pre / reference
        features[f"release_{name}_acceleration"] = change / max((widths[2] + widths[3]) / 2, .10)
        features[f"release_{name}_braking"] = part_of_motion(pre, approach)
        features[f"release_{name}_opening_overlap"] = (pre + post) / (2 * reference) * opening_delta
        features[f"recovery_{name}_motion_share"] = part_of_motion(recovery, post)
        features[f"recovery_{name}_relative_speed"] = recovery / reference
    for i, joint in enumerate(ARM):
        features[f"release_{joint}_grasp_displacement"] = abs(positions[3, i] - arm[grasp, i])
        features[f"release_{joint}_absolute_speed"] = abs(velocity[2, i])
    features.update(zip(QUALITY_COLUMNS, (
        travel / max(other_travel, 1e-8), extent, 1. - extent / duration,
        float(np.diff(np.quantile(grip, [.05, .95]))[0]), float(max(0., np.interp(at, time, opening))),
        at - time[0], openings, start - time[0],
    ), strict=True))
    return features


def extract_features(frames):
    travel = {side: joint_travel(frames, groups["arm"])[-1] for side, groups in GROUPS.items()}
    active = max(travel, key=travel.get)
    groups = GROUPS[active]
    time = frames["timestamp"].to_numpy()
    arm = frames[groups["arm"]].to_numpy()
    grip = frames[groups["hand"]].to_numpy().mean(axis=1)
    grasp, release, closure = grip_boundaries(grip)
    other = next(side for side in GROUPS if side != active)
    return {ACTIVE: active, GRASP: grasp, RELEASE: release,
            **active_arm_features(time, arm, grip, grasp, release),
            **placement_features(frames, groups, time, release, closure),
            **release_window_features(frames, groups, time, release, closure),
            **motion_features(time, arm, grip, closure, grasp, release, travel[active], travel[other])}


def fit_scaler(originals):
    features = originals.drop(columns=META)
    varying = features.columns[features.nunique() > 1]
    if varying.empty:
        raise ValueError("All development features are constant")
    return StandardScaler().fit(features[varying])


def standardize(scaler, episodes):
    return scaler.transform(episodes[scaler.feature_names_in_])


def episode_quality(episodes):
    flags = pd.Series("single_opening", index=episodes.index)
    flags.loc[episodes["opening_episodes"] > 1] = "multiple_openings"
    flags.loc[(episodes["opening_episodes"] == 0) | (episodes["opening_strength"] < .25)] = "weak_opening"
    flags.loc[episodes["arm_travel_ratio"] < 1.2] = "ambiguous_arm"
    return flags


def read_test(development_ids):
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = pd.read_csv(PREPROCESSING_RESULTS / "test_features.csv")
    if list(development[KEY]) != development_ids:
        raise ValueError("Saved model does not match development IDs; train it again")
    expected_groups = {(domain, label) for domain in DATA for label in LABELS}
    if (not test[KEY].is_unique or set(development_ids).intersection(test[KEY])
            or set(zip(test[DOMAIN], test[LABEL])) != expected_groups):
        raise ValueError("Test episodes must be distinct and cover both labels in each domain")
    return test


def check_extractor():
    time = np.array([0., .1, .2, .4, .5, .7, .8, 1.])
    moving = {column: 2 * time for column in GROUPS["r"]["arm"]}
    grip = np.array([0., 0., 1., 1., 1., .4, 0., 0.])
    moving.update({column: grip for column in GROUPS["r"]["hand"]})
    still = {column: np.zeros_like(time) for group in GROUPS["l"].values() for column in group}
    features = extract_features(pd.DataFrame({"timestamp": time, **still, **moving}))
    assert (features[ACTIVE], features[GRASP], features[RELEASE]) == ("r", 2, 5)
    assert len(CLASSIFICATION_FEATURES) == 117 and np.isclose(features["release_velocity_wr_p"], 2)
    assert np.isclose(features["release_wrist_speed_ratio"], 1)
    assert np.isclose(features["post_release_arm_speed_ratio"], 1)
    assert features["release_grip_opening_rate"] > 0
    assert np.isclose(features["release_wrist_motion_share"], .5)
    assert np.isclose(features["pre_release_wrist_tilt_speed_ratio"], 1.)
    assert 0. < features["pre_release_opening_share"] < 1.
    assert relative_speed(time, np.zeros_like(time), .15, .65) == 0
    assert grip_boundaries(np.zeros_like(time))[:2] == (2, 4)
    exchanged = pd.DataFrame({"timestamp": time,
                              **dict(zip(GROUPS["l"]["arm"] + GROUPS["l"]["hand"],
                                         moving.values(), strict=True)),
                              **{column: np.zeros_like(time)
                                 for column in GROUPS["r"]["arm"] + GROUPS["r"]["hand"]}})
    swapped = extract_features(exchanged)
    assert swapped.pop(ACTIVE) == "l" and features.pop(ACTIVE) == "r"
    assert swapped == features
    assert np.allclose([features[f"elapsed_{phase}_arm"] for phase in ("early", "middle", "late")], 1.)
    assert np.isclose(features["release_wrist_acceleration"], 0.)


def main():
    check_extractor()
    rows = []
    for domain, root in DATA.items():
        for label in LABELS:
            for path in sorted((root / label).glob("*.csv")):
                frames = read_episode(path, domain)
                episode_id = int(frames[ID].iat[0])
                features = extract_features(frames)
                rows.append({KEY: f"{domain}:{episode_id}", ID: episode_id, LABEL: label,
                             DOMAIN: domain, SOURCE: path.name, **features})
    originals = pd.DataFrame(rows).sort_values([DOMAIN, ID])
    feature_columns = originals.columns.difference(META)
    if not np.isfinite(originals[feature_columns].to_numpy()).all():
        raise ValueError("Expected finite episode features")
    if not originals[KEY].is_unique:
        duplicates = originals.loc[originals[KEY].duplicated(keep=False), KEY].unique()
        raise ValueError(f"Duplicate episode keys: {duplicates.tolist()}")

    development, test = [], []
    for domain in DATA:
        episodes = originals.loc[originals[DOMAIN] == domain]
        train, held_out = train_test_split(
            episodes, test_size=TEST_FRACTION, stratify=episodes[LABEL], random_state=SEED
        )
        if set(train[LABEL]) != set(LABELS) or set(held_out[LABEL]) != set(LABELS):
            raise ValueError(f"{domain}: both development and test need success and fail episodes")
        development.append(train)
        test.append(held_out)
    development, test = pd.concat(development), pd.concat(test)
    assert set(development[KEY]).isdisjoint(test[KEY]) and len(development) + len(test) == len(originals)
    PREPROCESSING_RESULTS.mkdir(parents=True, exist_ok=True)
    development.sort_values([DOMAIN, ID]).to_csv(PREPROCESSING_RESULTS / "features.csv", index=False)
    test.sort_values([DOMAIN, ID]).to_csv(PREPROCESSING_RESULTS / "test_features.csv", index=False)
    print(pd.crosstab([originals[DOMAIN], originals[LABEL]],
                      np.where(originals[KEY].isin(test[KEY]), "test", "development")).to_string())


if __name__ == "__main__":
    main()
