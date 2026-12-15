"""Evaluate the CSVs in the adjacent test folder using only Python's standard library."""

import csv
from bisect import bisect_left, bisect_right
from math import isfinite
from pathlib import Path
from statistics import NormalDist
from struct import Struct
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
CSV_META = ("episode_index", "frame_index", "index", "task_index", "timestamp")
ARM_AXES = ("sh_p", "sh_r", "sh_y", "el_p", "wr_p", "wr_r", "wr_y")
FINGERS = ("index", "middle", "ring", "pinky")
SIDES = {"l": "left", "r": "right"}
OBSERVATION = "observation.state."
OUTPUT_COLUMNS = ("file_name", "prediction", "motion_type", "episode_score", "error")
FLOAT32 = Struct("f")

# Frozen depth-2 tree and Ward calibration fitted on the original 72 development episodes.
TREE = (
    ("motion_early_arm", 0.7358005344867706, 1, 4),
    ("motion_early_wrist", 0.5904655754566193, 2, 3),
    "success", "success",
    ("elapsed_middle_wrist", 1.3043684363365173, 5, 6),
    "fail", "success",
)
WARD_CENTERS = ((-0.6401459889085998, -0.6882009910770567), (1.0082781561382659, 1.0832440300304806))
RELEASE_QUALITY = (0.55, 0.45)  # Fixed weights in MOTION_TYPES order
MOTION_TYPES = ("more_braking", "less_braking")
ARM_QUANTILES = (
    0.24813497216201388, 0.2701141206048888, 0.27894134366441403, 0.2968458495948728, 0.31401794825684226,
    0.3348470213569718, 0.34114321728481395, 0.34291147473518996, 0.3498668192591322, 0.361212571766183,
    0.3646417318936508, 0.3667081410767875, 0.37080171975199, 0.3934531510705041, 0.40057830412421114,
    0.4089637714913228, 0.41344662664717413, 0.4144433704209714, 0.42736691302273794, 0.4285738722865606,
    0.43095243558808144, 0.43798941676041997, 0.4458930670749562, 0.45610608842986566, 0.4569497813447165,
    0.45876491631456817, 0.4646556180844471, 0.4715842895540672, 0.48004358368170097, 0.48348114272619463,
    0.4905575859494666, 0.49632545949577495, 0.5041669275142528, 0.5144862997186939, 0.5173558932395953,
    0.5203383550542555, 0.530669360908286, 0.5360423572735858, 0.5420418951857777, 0.5484049399020122,
    0.5492884411197643, 0.5528027978894892, 0.56401996285237, 0.5758528345503189, 0.5993524744316399,
    0.6134564167656821, 0.6555145756923936, 0.68235542250245, 0.7281509593142623, 0.7908359471978123,
)
WRIST_QUANTILES = (
    0.16941392768350652, 0.19147970845175744, 0.20488261228845078, 0.22794881225695718, 0.24815220845905178,
    0.2806589798791123, 0.3106173034625735, 0.3188427894563105, 0.336801799043963, 0.35358162589921194,
    0.3589275126682528, 0.3687362378759801, 0.38376761230224193, 0.422469290660763, 0.43634884757936215,
    0.4658332307469695, 0.476201667882637, 0.4893175951979486, 0.49752757109370416, 0.5208631430167594,
    0.5490356964146003, 0.5616918887875053, 0.5668357708727414, 0.5726088970050175, 0.5862565113691921,
    0.5931195721105497, 0.6022958516736491, 0.606636933668473, 0.6256985133786142, 0.652422423621137,
    0.66102410265999, 0.6923579879171853, 0.7054486018037093, 0.7139479622387273, 0.7214413802754893,
    0.7303330449034819, 0.7386876971846418, 0.7470019494509584, 0.7721804355955982, 0.7773828115133584,
    0.7907680890847003, 0.8044645323761374, 0.812334784872199, 0.8200486853129934, 0.8251779424952778,
    0.8323916214672971, 0.8399615089744178, 0.8543399630306991, 0.8883985663643771, 0.9150139278002103,
)
STANDARD_NORMAL = NormalDist()
NORMAL_LIMITS = (-5.199337582605575, 5.19933758270342)


def read_episode(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        common = any(name.startswith(OBSERVATION) for name in header)
        prefix = OBSERVATION if common else "state."
        arm_columns = {side: [f"{side}_{axis}" for axis in ARM_AXES] for side in SIDES}
        hands = {side: [f"{name}_{finger}" if common else f"{side}_hand_{finger}" for finger in FINGERS]
                 for side, name in SIDES.items()}
        thumbs = [joint for side, name in SIDES.items() for joint in
                  ((f"{name}_thumb", f"{name}_thumb_aux") if common else (f"{side}_hand_thumb_p", f"{side}_hand_thumb_y"))]
        joints = [joint for side in SIDES for joint in arm_columns[side] + hands[side]] + thumbs
        expected = {*CSV_META, *(kind + joint for joint in joints for kind in (prefix, "action."))}
        if len(header) != len(expected) or set(header) != expected:
            raise ValueError(f"Invalid columns (missing={sorted(expected - set(header))}, extra={sorted(set(header) - expected)})")
        time, arms, grip = [], {side: [] for side in SIDES}, {side: [] for side in SIDES}
        episode_ids, task_ids = set(), set()
        previous_index = -1
        for values in reader:
            if not values or len(values) == 1 and not values[0].strip():
                continue
            if len(values) != len(header):
                raise ValueError(f"CSV line {reader.line_num}: expected {len(header)} values")
            row = dict(zip(header, map(float, values)))
            if not all(map(isfinite, row.values())):
                raise ValueError("CSV values must be finite")
            if any(row[name] < 0 or not row[name].is_integer() for name in ("episode_index", "task_index", "index")):
                raise ValueError("Episode, task, and row IDs must be nonnegative integers")
            if row["frame_index"] != len(time):
                raise ValueError("frame_index must be consecutive and start at zero")
            if row["index"] <= previous_index or time and row["timestamp"] <= time[-1]:
                raise ValueError("timestamp and index must increase strictly")
            episode_ids.add(int(row["episode_index"]))
            task_ids.add(int(row["task_index"]))
            previous_index = row["index"]
            time.append(row["timestamp"])
            for side in SIDES:
                arms[side].append(tuple(row[prefix + column] for column in arm_columns[side]))
                grip[side].append(sum(row[prefix + column] for column in hands[side]) / len(FINGERS))
    if len(time) < 6 or len(episode_ids) != 1 or len(task_ids) != 1:
        raise ValueError("Expected at least six frames with one episode ID and one task ID")
    return time, arms, grip


def interpolate(x, coordinates, values):
    right = bisect_right(coordinates, x)
    if right == 0:
        return values[0]
    if right == len(coordinates):
        return values[-1]
    left = right - 1
    return values[left] + (values[right] - values[left]) / (coordinates[right] - coordinates[left]) * (x - coordinates[left])


def joint_paths(positions):
    paths = [(0.0,) * len(ARM_AXES)]
    traveled = 0.0
    for before, after in zip(positions, positions[1:]):
        steps = [abs(second - first) for first, second in zip(before, after)]
        traveled += sum(steps) / len(ARM_AXES)
        paths.append(tuple(total + step for total, step in zip(paths[-1], steps)))
    return traveled, tuple(zip(*paths))


def grip_boundaries(grip):
    ordered = sorted(grip)

    def quantile(probability):
        index = probability * (len(ordered) - 1)
        low = int(index)
        fraction = index - low
        lower, upper = ordered[low:low + 2]
        change = upper - lower
        return lower + change * fraction if fraction < 0.5 else upper - change * (1 - fraction)

    low, high = quantile(0.05), quantile(0.95)
    closure = [(value - low) / max(high - low, 1e-8) for value in grip]
    grasp = next((i for i, value in enumerate(closure) if value >= 0.85), len(grip) // 3)
    release = next((i for i in range(grasp + 1, len(grip)) if closure[i] < 0.75), 2 * len(grip) // 3)
    grasp = max(2, min(grasp, len(grip) - 4))
    release = max(grasp + 2, min(release, len(grip) - 2))
    return grasp, release, closure


def motion_features(time, paths, grip):
    activity = [sum(frame) / len(ARM_AXES) for frame in zip(*paths)]
    start, end = time[0], time[-1]
    if activity[-1] > 0:
        start, end = (interpolate(fraction * activity[-1], activity, time) for fraction in (0.02, 0.98))

    def travel(a, b, group):
        return sum(interpolate(b, time, path) - interpolate(a, time, path) for path in group) / len(group)

    def relative_speed(a, b, phase, group):
        third = (b - a) / 3
        return 3 * travel(a + phase * third, a + (phase + 1) * third, group) / max(travel(a, b, group), 1e-8)

    wrist = paths[4:]
    features = {
        "motion_early_arm": relative_speed(start, end, 0, paths),
        "motion_early_wrist": relative_speed(start, end, 0, wrist),
        "elapsed_middle_wrist": relative_speed(time[0], time[-1], 1, wrist),
    }
    grasp, release, closure = grip_boundaries(grip)
    openings = ((interpolate(at - 0.3, time, closure) - interpolate(at + 0.3, time, closure), at)
                for at in time if time[grasp] + 0.3 <= at <= time[-1] - 0.3)
    opening, at = max(openings, key=lambda item: item[0], default=(0.0, time[release]))
    if opening < 0.25:
        at = time[release]

    def mean_speed(a, b, group):
        a, b = max(time[0], a), min(time[-1], b)
        return travel(a, b, group) / (b - a) if b - a >= 0.10 else 0.0

    braking = []
    for group in (paths, wrist):
        approach = mean_speed(at - 1.2, at - 0.6, group)
        before = mean_speed(at - 0.3, at, group)
        total = before + approach
        braking.append(before / total if total > 0 else 0.5)
    if not all(map(isfinite, (*features.values(), *braking))):
        raise ValueError("Preprocessing produced a non-finite feature")
    return features, braking


def classify(features):
    node = TREE[0]
    while not isinstance(node, str):
        name, threshold, left, right = node
        # The trained tree compares float32 inputs against its exported thresholds.
        value = FLOAT32.unpack(FLOAT32.pack(features[name]))[0]
        node = TREE[left if value <= threshold else right]
    return node


def normal_quantile(value, quantiles):
    if value - 1e-7 < quantiles[0]:
        return NORMAL_LIMITS[0]
    if value + 1e-7 > quantiles[-1]:
        return NORMAL_LIMITS[1]
    left = bisect_left(quantiles, value)
    right = bisect_right(quantiles, value)
    if left != right:
        rank = (left + right - 1) / 2
    else:
        rank = left - 1 + (value - quantiles[left - 1]) / (quantiles[left] - quantiles[left - 1])
    calibrated = STANDARD_NORMAL.inv_cdf(rank / (len(quantiles) - 1))
    return max(NORMAL_LIMITS[0], min(calibrated, NORMAL_LIMITS[1]))


def evaluate(path):
    time, arms, grip = read_episode(path)
    travel = {side: joint_paths(arm) for side, arm in arms.items()}
    side = max(travel, key=lambda key: travel[key][0])
    features, braking = motion_features(time, travel[side][1], grip[side])
    prediction = classify(features)
    calibrated = [normal_quantile(value, quantiles) for value, quantiles in zip(braking, (ARM_QUANTILES, WRIST_QUANTILES))]
    cluster = min(range(len(WARD_CENTERS)), key=lambda i: sum((x - center) ** 2 for x, center in zip(calibrated, WARD_CENTERS[i])))
    quality = RELEASE_QUALITY[cluster]
    return {"prediction": prediction, "motion_type": MOTION_TYPES[cluster],
            "episode_score": f"{90 * (prediction == 'success') + 10 * quality:.2f}"}


def main(test_dir=ROOT / "test", output=ROOT / "result.csv"):
    if not test_dir.is_dir():
        raise SystemExit(f"Test folder does not exist: {test_dir}")
    paths = sorted(path for path in test_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".csv")
    errors = 0
    with NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for path in paths:
                row = {"file_name": path.relative_to(test_dir).as_posix()}
                try:
                    row.update(evaluate(path))
                except (OSError, ValueError, OverflowError, csv.Error) as error:
                    row["error"] = str(error)
                    errors += 1
                writer.writerow(row)
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{len(paths) - errors}/{len(paths)} CSV files evaluated: {output}")
    if errors:
        print(f"{errors} files could not be evaluated. See the error column.")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
