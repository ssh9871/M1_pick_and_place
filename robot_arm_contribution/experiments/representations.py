"""Build label-free representations of full and event-aligned robot trajectories."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

SOURCE = Path(os.environ.get("ROBOT_PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
TEMPO = [f"{scope}_{phase}_{joint}" for scope in ("elapsed", "motion")
         for phase in ("early", "middle", "late") for joint in ("arm", "wrist")]
TEMPO_SMALL = [f"{scope}_{phase}_{joint}" for scope in ("elapsed", "motion")
               for phase in ("early", "middle") for joint in ("arm", "wrist")]
EVENT = [f"release_{joint}_{metric}" for joint in ("arm", "wrist", "tilt")
         for metric in ("relative_speed", "braking", "opening_overlap")]
EVENT += ["release_opening_speed", "carry_grip_variation", "carry_motion_fraction"]
GROUPS = (slice(0, 3), slice(3, 4), slice(4, 7))


def interpolate(time, values, target):
    return np.column_stack([np.interp(target, time, channel) for channel in values.T])


def raw_features(pre, row):
    frame = pre.read_episode(pre.episode_path(row), row[pre.DOMAIN])
    group = pre.GROUPS[row[pre.ACTIVE]]
    time = frame.timestamp.to_numpy()
    arm = frame[group["arm"]].to_numpy()
    grip = frame[group["hand"]].to_numpy().mean(axis=1)
    grasp, release, closure = pre.grip_boundaries(grip)
    cumulative = np.vstack([np.zeros(arm.shape[1]), np.abs(np.diff(arm, axis=0)).cumsum(axis=0)])
    motion = cumulative.mean(axis=1)
    start, end = np.interp(motion[-1] * np.array([.02, .98]), motion, time)
    channels = np.column_stack([arm - arm[0], np.clip(closure, 0, 1)])
    norm = np.maximum(np.quantile(arm, .95, axis=0) - np.quantile(arm, .05, axis=0), .12)
    normalized = channels / np.r_[norm, 1]
    sequence = np.clip(interpolate(time, normalized, np.linspace(time[0], time[-1], 36)), -3, 3)
    active = np.clip(interpolate(time, normalized, np.linspace(start, end, 36)), -3, 3)
    aligned_grid = np.concatenate([np.linspace(a, b, 12, endpoint=False) for a, b in
                                   zip(time[[0, grasp, release]], time[[grasp, release, -1]])])
    aligned = np.clip(interpolate(time, normalized, aligned_grid), -3, 3)
    phase_path = []
    for i, (a, b) in enumerate(zip(time[[0, grasp, release]], time[[grasp, release, -1]])):
        grid = np.linspace(a, b, 5)
        path = np.diff(interpolate(time, cumulative, grid), axis=0)
        speeds = np.column_stack([path[:, group_slice].mean(axis=1) for group_slice in GROUPS])
        # Each group is described by the fraction of its path spent in this phase.
        total = [cumulative[-1, group_slice].mean() for group_slice in GROUPS]
        phase_path.extend((speeds / np.maximum(total, .01)).ravel())
    # Real samples can have a higher frame rate. Use identical physical-time windows.
    anchor = time[0] + row["placement_time"]
    release_grid = np.clip(anchor + np.linspace(-1.2, 1.2, 25), time[0], time[-1])
    release_window = interpolate(time, normalized, release_grid)
    release_window[:, :7] -= release_window[12, :7]
    # Aggregate signed-axis differences into rotation magnitudes for a second, mirror-insensitive view.
    differences = np.diff(active, axis=0, prepend=active[:1])
    active_speed = np.column_stack([np.abs(differences[:, s]).mean(axis=1) for s in GROUPS] + [active[:, 7]])
    event_windows = []
    for anchor_time in [time[grasp], anchor]:
        windows = np.clip(anchor_time + np.array([-.9, -.6, -.3, 0., .3, .6, .9]), time[0], time[-1])
        path = np.diff(interpolate(time, cumulative, windows), axis=0)
        speed = path / np.maximum(np.diff(windows), .10)[:, None]
        for s in GROUPS:
            local_speed = speed[:, s].mean(axis=1)
            global_speed = cumulative[-1, s].mean() / max(end-start, .1)
            event_windows.extend((local_speed / max(global_speed, .01)).clip(0, 8))
        event_windows.extend(np.diff(np.interp(windows, time, closure)).clip(-2, 2))
    return {"sequence": sequence, "active": active, "aligned": aligned,
            "release_window": release_window, "active_speed": active_speed,
            "phase_path": np.array(phase_path), "event_windows": np.array(event_windows)}


def random_conv(sequence, n_kernels=256):
    """Deterministic multichannel random convolutions with proportion-positive and max pooling."""
    rng = np.random.default_rng(42)
    n, length, channels = sequence.shape
    scale = np.maximum(sequence.std(axis=1, keepdims=True), .02)
    sequence = (sequence - sequence.mean(axis=1, keepdims=True)) / scale
    features = np.empty((n, n_kernels * 2))
    for i in range(n_kernels):
        width = int(rng.choice([3, 5, 7]))
        dilation = int(rng.choice([1, 2, 3]))
        kernel = rng.normal(size=(width, channels))
        kernel -= kernel.mean(axis=0)
        kernel /= np.linalg.norm(kernel)
        count = length - (width - 1) * dilation
        response = sum(sequence[:, j*dilation:j*dilation+count] @ kernel[j] for j in range(width))
        response += rng.uniform(-1, 1)
        features[:, 2*i] = (response > 0).mean(axis=1)
        features[:, 2*i + 1] = response.max(axis=1)
    return features


def dtw_distances(sequence, band=5):
    """Banded DTW, calculated simultaneously for all pairs of resampled trajectories."""
    n, length, _ = sequence.shape
    previous = np.full((length+1, n, n), np.inf)
    previous[0].fill(0)
    for i in range(1, length+1):
        current = np.full_like(previous, np.inf)
        for j in range(max(1, i-band), min(length, i+band)+1):
            costs = cdist(sequence[:, i-1], sequence[:, j-1], metric="sqeuclidean")
            current[j] = costs + np.minimum(np.minimum(previous[j], current[j-1]), previous[j-1])
        previous = current
    out = np.sqrt(previous[-1] / length)
    assert np.allclose(out, out.T) and np.allclose(np.diag(out), 0)
    return out


def load(source=SOURCE):
    sys.path.insert(0, str(source))
    import preprocess as pre
    paths = source / "results/preprocessing"
    dev = pd.read_csv(paths / "features.csv")
    held = pd.read_csv(paths / "test_features.csv")
    data = pd.concat([dev, held], ignore_index=True)
    assert (len(dev), len(held)) == (72, 19) and data.episode_key.is_unique
    raw = [raw_features(pre, row) for row in data.to_dict("records")]
    arrays = {name: np.stack([row[name] for row in raw]) for name in raw[0]}
    arrays.update({"tempo": data[TEMPO].to_numpy(), "tempo8": data[TEMPO_SMALL].to_numpy(),
                   "hypothesis2": data[["motion_early_arm","elapsed_middle_wrist"]].to_numpy(),
                   "event": data[EVENT].to_numpy(),
                   "tempo_event": data[TEMPO+EVENT].to_numpy()})
    # Extra physical views retain ordering, while trajectory normalization is per episode.
    for name in ("sequence", "active", "aligned", "release_window", "active_speed"):
        arrays[name+"_conv"] = random_conv(arrays[name])
        arrays[name+"_flat"] = arrays[name].reshape(len(data), -1)
    for name, seq in {"dtw_active":arrays["active"], "dtw_aligned":arrays["aligned"],
                      "dtw_speed":arrays["active_speed"]}.items():
        arrays[name] = dtw_distances(seq)
    assert all(np.isfinite(values).all() for values in arrays.values())
    return data, arrays
