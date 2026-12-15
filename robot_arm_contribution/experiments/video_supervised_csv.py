"""Train with video release/posture labels, then infer from CSV features alone."""
import os
import sys
from dataclasses import dataclass

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO
from video_release_check import FEATURES, derive, last_complete_opening

OFFSETS = np.round(np.arange(-1.5, 1.50001, .05), 2)
REAL_POSE = {"upright": 0., "leaning": .5, "side": 1.}
SIM_POSE = {"aligned": 0., "oblique": .5, "diagonal": 1.}
BASE_COLUMNS = TEMPO + FEATURES + ["grasp_fraction", "first_open_fraction", "last_open_fraction", "log_duration"]


@dataclass(frozen=True)
class CSVFeatures:
    base: np.ndarray
    windows: np.ndarray
    sustained: np.ndarray
    duration: np.ndarray

    def take(self, rows):
        return CSVFeatures(self.base[rows], self.windows[rows], self.sustained[rows], self.duration[rows])

    def at_offsets(self, offsets):
        grid = np.abs(offsets[:, None] - OFFSETS).argmin(axis=1)
        time = np.clip(self.sustained + offsets, 0., self.duration)
        return np.column_stack([self.windows[np.arange(len(offsets)), grid], time / self.duration])


def read_csv_episode(pre, row):
    frame = pre.read_episode(pre.episode_path(row), row.domain)
    time = frame.timestamp.to_numpy() - frame.timestamp.iloc[0]
    groups = pre.GROUPS[row.active_side]
    arm = frame[groups["arm"]].to_numpy()
    fingers = frame[groups["hand"]].to_numpy()
    grasp, release, hand = pre.grip_boundaries(fingers.mean(axis=1))
    low, high = np.quantile(fingers, [.05, .95], axis=0)
    fingers = np.clip((fingers-low) / np.maximum(high-low, .03), 0., 1.)
    sustained = last_complete_opening(time, np.clip(hand, 0., 1.), time[grasp], time[release])
    event = [derive(time, arm, fingers, hand, time[grasp], at) for at in
             np.clip(sustained + OFFSETS, time[grasp] + .01, time[-1])]
    windows = np.array([[item[name] for name in FEATURES] for item in event])
    baseline = np.r_[row[TEMPO].to_numpy(dtype=float), windows[len(OFFSETS)//2],
                     time[grasp]/time[-1], time[release]/time[-1], sustained/time[-1], np.log1p(time[-1])]
    return baseline, windows, sustained, time


def read_video_targets(data, time, sustained):
    failure = pd.read_csv(OUT / "video_failure_notes.csv")
    success = pd.read_csv(OUT / "video_success_windows.csv")
    frame = pd.concat([failure, success]).set_index("episode_key").loc[data.episode_key]
    posture = pd.read_csv(OUT / "video_posture_labels.csv").set_index("episode_key").loc[data.episode_key].pose
    bounds = [clock[[last, first]] for clock, (last, first) in
              zip(time, frame[["last_held_frame", "first_separated_frame"]].astype(int).itertuples(index=False, name=None))]
    bounds = np.array(bounds)
    offsets = bounds.mean(axis=1) - sustained
    targets = np.column_stack([offsets, posture.map(REAL_POSE), posture.map(SIM_POSE)])
    return targets, bounds


def auxiliary_predictions(train, targets, test):
    output = []
    for i, regularizer in enumerate((15., 25., 25.)):
        y = targets[:, i]
        known = np.isfinite(y)
        lowest, highest = (-1.5, 1.5) if i == 0 else (0., 1.)
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=regularizer))
        estimator.fit(train[known], np.clip(y[known], lowest, highest))
        output.append(estimator.predict(test).clip(lowest, highest))
    return np.column_stack(output)


def cross_fitted_auxiliary(train, targets, groups, test, seed):
    splitter = StratifiedKFold(4, shuffle=True, random_state=seed)
    estimates = np.full(targets.shape, np.nan)
    for fitting, validation in splitter.split(train, groups):
        estimates[validation] = auxiliary_predictions(train[fitting], targets[fitting], train[validation])
    assert np.isfinite(estimates).all()
    return estimates, auxiliary_predictions(train, targets, test)


def mlp_predict(train, y, extra, test):
    scaler = StandardScaler().fit(train)
    x = np.column_stack([scaler.transform(train).clip(-5, 5), np.ones(len(train))])
    new_x = np.column_stack([scaler.transform(test).clip(-5, 5), np.ones(len(test))])
    available = np.isfinite(extra)
    means = np.nanmean(extra, axis=0) if extra.size else np.array([])
    spreads = np.maximum(np.nanstd(extra, axis=0), .15) if extra.size else np.array([])
    targets = np.where(available, np.clip((extra-means)/spreads, -3, 3), 0.)
    aux_weight = .30 / max(extra.shape[1], 1)
    weights = aux_weight / np.maximum(available.sum(axis=0), 1)
    n_inputs, hidden, n_outputs = x.shape[1], 7, 1 + extra.shape[1]
    cut = n_inputs * hidden

    def matrices(vector):
        return vector[:cut].reshape(n_inputs, hidden), vector[cut:].reshape(hidden+1, n_outputs)

    def objective(vector):
        w, v = matrices(vector)
        h = np.tanh(x @ w)
        z = h @ v[:-1] + v[-1]
        primary = z[:,0]
        loss = (np.logaddexp(0, primary) - primary*y).mean()
        residual = (z[:, 1:] - targets) * available
        loss += .5 * np.sum(residual**2 * weights)
        delta = np.column_stack([(expit(primary)-y)/len(y), residual*weights])
        grad_v = np.vstack([h.T @ delta, delta.sum(axis=0)])
        grad_w = x.T @ ((delta @ v[:-1].T) * (1 - h*h))
        penalty = .040
        loss += .5*penalty*(np.sum(w[:-1]**2) + np.sum(v[:-1]**2))
        grad_w[:-1] += penalty*w[:-1]
        grad_v[:-1] += penalty*v[:-1]
        return loss, np.r_[grad_w.ravel(), grad_v.ravel()]

    probabilities = []
    for seed in (987, 1451):
        initial = np.random.default_rng(seed).normal(0, .12, cut + (hidden+1)*n_outputs)
        fit = minimize(objective, initial, method="L-BFGS-B", jac=True, options={"maxiter": 150, "ftol": 1e-7})
        assert np.isfinite(fit.fun)
        w, v = matrices(fit.x)
        probabilities.append(expit(np.tanh(new_x @ w) @ v[:-1,0] + v[-1,0]))
    return np.mean(probabilities, axis=0)


def fit_predict(train, label, stratify, video_training_targets, test, seed):
    """The test argument has CSV arrays only. No video/test labels enter fitting or prediction."""
    estimates, out = cross_fitted_auxiliary(train.base, video_training_targets, stratify, test.base, seed)
    tr_event, te_event = train.at_offsets(estimates[:, 0]), test.at_offsets(out[:, 0])
    teacher_event = train.at_offsets(np.clip(video_training_targets[:, 0], -1.5, 1.5))
    n_tempo = len(TEMPO)
    tr_tempo, te_tempo = train.base[:, :n_tempo], test.base[:, :n_tempo]
    compact = [FEATURES.index(name) for name in ("pre_wrist_motion", "tilt_from_hold", "opening_rate")] + [-1]
    variants = {
        "tree_5": (tr_tempo, te_tempo, 5),
        "tree_10": (tr_tempo, te_tempo, 10),
        "tree_tempo_time": (np.c_[tr_tempo, estimates[:, :1]], np.c_[te_tempo, out[:, :1]], 10),
        "tree_tempo_pose": (np.c_[tr_tempo, estimates[:, 1:]], np.c_[te_tempo, out[:, 1:]], 10),
        "tree_tempo_both": (np.c_[tr_tempo, estimates], np.c_[te_tempo, out], 10),
        "tree_tempo_realigned": (np.c_[tr_tempo, tr_event[:, compact]], np.c_[te_tempo, te_event[:, compact]], 10),
        "tree_csv_rich": (train.base, test.base, 10),
        "tree_video_time": (np.c_[train.base, tr_event], np.c_[test.base, te_event], 10),
        "tree_video_time_teacher": (np.c_[train.base, teacher_event], np.c_[test.base, te_event], 10),
        "tree_video_pose": (np.c_[train.base, estimates[:, 1:]], np.c_[test.base, out[:, 1:]], 10),
        "tree_video_both": (np.c_[train.base, tr_event, estimates[:, 1:]], np.c_[test.base, te_event, out[:, 1:]], 10),
    }
    output = {}
    for name, (x, z, leaf) in variants.items():
        model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=leaf, random_state=42).fit(x, label)
        output[name] = (model.predict(z), model.predict_proba(z)[:, 1])
    for name, x, z in (
        ("logistic_csv_rich", train.base, test.base),
        ("logistic_video_time", np.c_[train.base, tr_event], np.c_[test.base, te_event]),
        ("logistic_video_pose", np.c_[train.base, estimates[:, 1:]], np.c_[test.base, out[:, 1:]]),
        ("logistic_video_both", np.c_[train.base, tr_event, estimates[:, 1:]], np.c_[test.base, te_event, out[:, 1:]]),
    ):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=400)).fit(x, label)
        output[name] = (model.predict(z), model.predict_proba(z)[:, 1])
    for name, positions in (("mlp_csv", []), ("mlp_video_time", [0]), ("mlp_video_pose", [1,2]), ("mlp_video_both", [0,1,2])):
        aux = video_training_targets[:, positions].copy()
        if 0 in positions:
            aux[:, 0] = np.clip(aux[:, 0], -1.5, 1.5)
        probability = mlp_predict(train.base, (label=="success").astype(float), aux, test.base)
        output[name] = (np.where(probability > .5, "success", "fail"), probability)
        probability = mlp_predict(tr_tempo, (label=="success").astype(float), aux, te_tempo)
        tempo_name = name.replace("mlp_", "mlp_tempo_", 1)
        output[tempo_name] = (np.where(probability > .5, "success", "fail"), probability)
    return output, out


def main():
    sys.path.insert(0, str(SOURCE))
    import preprocess as pre

    paths = SOURCE / "results/preprocessing"
    development, reference = pd.read_csv(paths / "features.csv"), pd.read_csv(paths / "test_features.csv")
    data = pd.concat([development, reference], ignore_index=True)
    base, windows, sustained, clocks = zip(*(read_csv_episode(pre, row) for _, row in data.iterrows()))
    source = CSVFeatures(np.asarray(base), np.asarray(windows), np.asarray(sustained),
                         np.asarray([clock[-1] for clock in clocks]))
    assert np.isfinite(source.base).all() and source.base.shape[1] == len(BASE_COLUMNS)
    video, intervals = read_video_targets(data, clocks, source.sustained)
    train, ref = np.arange(len(development)), np.arange(len(development), len(data))
    y, strata = data.label.to_numpy(), (data.domain + "/" + data.label).to_numpy()
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=8, random_state=7105)
    rows, aux_rows = [], []

    def assess(stage, repeat, fitting, held, seed):
        assert not np.intersect1d(fitting, held).size
        guesses, extra = fit_predict(source.take(fitting), y[fitting], strata[fitting],
                                     video[fitting], source.take(held), seed)
        for name, (predicted, probability) in guesses.items():
            rows.extend(dict(stage=stage, repeat=repeat, index=i, model=name, predicted=p, probability=s)
                        for i, p, s in zip(held, predicted, probability))
        # Test-side video labels are used here only to score the already returned auxiliary predictions.
        for i, pred in zip(held, extra):
            aux_rows.append(dict(stage=stage, repeat=repeat, episode_key=data.episode_key.iloc[i],
                                 domain=data.domain.iloc[i], csv_release=source.sustained[i],
                                 predicted_release=source.sustained[i]+pred[0],
                                 video_release=intervals[i].mean(),
                                 video_start=intervals[i,0], video_end=intervals[i,1],
                                 predicted_real_pose=pred[1], predicted_sim_pose=pred[2],
                                 video_real_pose=video[i,1], video_sim_pose=video[i,2]))

    for k, (fitting, held) in enumerate(folds.split(train, strata[train])):
        assess("development", k//5, fitting, held, 9910+k)
    print("Development folds complete", flush=True)
    assess("reference", 42, train, ref, 42)
    history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
    for split in history.itertuples():
        if split.seed != 42:
            test = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            assess("resplits", split.seed, np.flatnonzero(~test), np.flatnonzero(test), split.seed)
            if split.seed % 20 == 0:
                print(f"Resplit {split.seed} complete", flush=True)

    table = pd.DataFrame(rows).set_index("index")
    scores = []
    for (stage, repeat, name), group in table.groupby(["stage", "repeat", "model"]):
        index = group.index.to_numpy()
        assert group.index.is_unique and len(group) == (len(development) if stage == "development" else len(reference))
        p = np.where(y[index] == "success", group.probability, 1 - group.probability)
        scores.append(dict(stage=stage, repeat=repeat, model=name, log_loss=-np.log(p.clip(1e-6, 1.)).mean(),
                           **metrics(data, index, group.predicted.to_numpy())))
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "video_supervised_csv_scores.csv", index=False)
    table["episode_key"] = data.episode_key.to_numpy()[table.index]
    table.reset_index(drop=True).to_csv(OUT / "video_supervised_csv_predictions.csv", index=False)
    pd.DataFrame(aux_rows).to_csv(OUT / "video_supervised_csv_auxiliary.csv", index=False)
    print(scores.groupby(["stage", "model"])[["accuracy", "domain_balanced", "real_balanced", "sim_balanced", "fail_correct"]]
          .mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
