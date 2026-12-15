"""Compare small temporal learners and TabPFN without using the holdout for selection."""
import argparse
import json
import logging
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from benchmark import metrics
from representations import SOURCE, load

OUT = Path(__file__).resolve().parent
logging.getLogger("hmmlearn").setLevel(logging.ERROR)


def warp(sequences, random):
    """Resample around small shifts within each third while retaining its endpoints."""
    n, length, channels = sequences.shape
    out = np.empty_like(sequences)
    for source, target in zip(sequences, out):
        for indices in np.array_split(np.arange(length), 3):
            progress = np.linspace(0, 1, len(indices))
            perturbed = progress + random.uniform(-.08, .08) * np.sin(np.pi * progress)
            for channel in range(channels):
                target[indices, channel] = np.interp(perturbed, progress, source[indices, channel])
    return out


def make_network(torch, architecture, channels):
    nn = torch.nn
    if architecture == "cnn":
        return nn.Sequential(nn.Conv1d(channels, 12, 5, padding=2), nn.GELU(),
                             nn.Conv1d(12, 8, 3, padding=1), nn.GELU(),
                             nn.AdaptiveAvgPool1d(3), nn.Flatten(), nn.Linear(24, 2))

    class TinyGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(channels, 8, batch_first=True)
            self.out = nn.Linear(24, 2)

        def forward(self, inputs):
            sequence, _ = self.gru(inputs.transpose(1, 2))
            thirds = sequence.split(sequence.shape[1] // 3, dim=1)
            pooled = torch.cat([third.mean(dim=1) for third in thirds], dim=1)
            return self.out(pooled)

    return TinyGRU()


def predict(configuration, data, arrays, train, valid, checkpoint):
    architecture, view, setting = configuration
    values = arrays[view]
    training, checking = values[train], values[valid]
    labels = data.label.to_numpy()[train]
    if architecture == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = TabPFNClassifier(model_path=checkpoint.resolve(), device=device,
                                 n_estimators=4, random_state=42)
        return model.fit(training, labels).predict(checking)

    channels = training.shape[-1]
    scaler = StandardScaler().fit(training.reshape(-1, channels))
    shape = training.shape
    training = scaler.transform(training.reshape(-1, channels)).reshape(shape).clip(-8, 8)
    checking = scaler.transform(checking.reshape(-1, channels)).reshape(checking.shape).clip(-8, 8)
    if architecture == "hmm":
        from hmmlearn.hmm import GaussianHMM
        models = []
        for label in ["fail", "success"]:
            examples = training[labels == label]
            model = GaussianHMM(n_components=setting, covariance_type="diag", min_covar=.06,
                                n_iter=35, random_state=42)
            model.fit(np.concatenate(examples), lengths=[len(row) for row in examples])
            models.append(model)
        scores = np.array([[model.score(row) for model in models] for row in checking])
        return np.where(scores[:, 1] > scores[:, 0], "success", "fail")
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if setting == "warp":
        training = np.concatenate([training, warp(training, np.random.default_rng(42))])
        labels = np.tile(labels, 2)
    inputs = torch.from_numpy(training.transpose(0, 2, 1)).float()
    known = torch.from_numpy((labels == "success").astype(np.int64))
    unknown = torch.from_numpy(checking.transpose(0, 2, 1)).float()
    model = make_network(torch, architecture, channels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, weight_decay=.03)
    for _ in range(60):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(inputs), known)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        cls = model(unknown).argmax(dim=1).numpy()
    return np.where(cls == 1, "success", "fail")


def cv_scores(spec, data, arrays, indices, folds, checkpoint):
    rows = []
    predictions = np.full(len(indices), "", dtype="<U7")
    for train, test in folds:
        predictions[test] = predict(spec, data, arrays, indices[train], indices[test], checkpoint)
    assert np.isin(predictions, ["fail", "success"]).all()
    return metrics(data, indices, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["neural", "tabpfn"])
    parser.add_argument("mode", choices=["development", "holdout", "resplit"])
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.family == "tabpfn" and args.checkpoint is None:
        parser.error("--checkpoint is required for TabPFN")
    data, arrays = load()
    dev, held = np.arange(72), np.arange(72, 91)
    key = args.family
    if args.family == "tabpfn":
        bank = [("tabpfn", view, "fixed") for view in ["tempo", "tempo8", "event", "tempo_event", "phase_path"]]
    else:
        bank = [(model, view, setting)
                for model in ["cnn", "gru"] for view in ["active", "aligned", "active_speed"]
                for setting in ["original", "warp"]]
        bank += [("hmm", view, k) for view in ["active_speed", "aligned"] for k in [2, 3, 4]]
    frozen = OUT / f"{key}_frozen.json"
    if args.mode == "resplit":
        if key != "tabpfn":
            parser.error("resplit is implemented for the frozen TabPFN configuration")
        [spec] = json.loads(frozen.read_text(encoding="utf-8"))["winners"]
        history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
        rows = []
        for split in history.itertuples():
            is_test = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            train, test = np.flatnonzero(~is_test), np.flatnonzero(is_test)
            prediction = predict(spec, data, arrays, train, test, args.checkpoint)
            rows.append({"seed": split.seed, "configuration": "|".join(map(str, spec)),
                         **metrics(data, test, prediction)})
            if split.seed % 20 == 0:
                print(f"TabPFN historical split {split.seed} complete", flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / "tabpfn_resplits.csv", index=False)
        print(frame[frame.seed.ne(42)].mean(numeric_only=True).to_string(), flush=True)
        return
    if args.mode == "holdout":
        choices = json.loads(frozen.read_text(encoding="utf-8"))
        rows = []
        for spec in choices["winners"]:
            guess = predict(spec, data, arrays, dev, held, args.checkpoint)
            rows.append({"configuration": "|".join(map(str, spec)), **metrics(data, held, guess)})
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT / f"{key}_reference_holdout.csv", index=False)
        print(frame.to_string(index=False))
        return
    strata = (data.domain + "/" + data.label).to_numpy()
    outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(dev, strata[dev]))
    selection = []
    for spec in bank:
        for repeat in range(3):
            score = cv_scores(spec, data, arrays, dev, outer[repeat*5:repeat*5+5], args.checkpoint)
            selection.append({"configuration": "|".join(map(str, spec)),
                              "model": spec[0], "repeat": repeat+1, **score})
        print(f"{spec} screening complete", flush=True)
    screening = pd.DataFrame(selection)
    screening.to_csv(OUT / f"{key}_screening.csv", index=False)
    models = list(dict.fromkeys(spec[0] for spec in bank))
    predicted = {model: np.full((3, len(dev)), "", dtype="<U7") for model in models}
    for i, (train, test) in enumerate(outer):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=142+i).split(dev[train], strata[train]))
        for model in models:
            choices = [spec for spec in bank if spec[0] == model]
            outcomes = [cv_scores(spec, data, arrays, train, inner, args.checkpoint) for spec in choices]
            best = max(range(len(choices)), key=lambda j: (outcomes[j]["domain_balanced"], outcomes[j]["accuracy"]))
            predicted[model][i//5, test] = predict(choices[best], data, arrays, train, test, args.checkpoint)
        print(f"{key} nested {i+1}/15", flush=True)
    nested = []
    for name, predictions in predicted.items():
        assert np.isin(predictions, ["fail", "success"]).all()
        nested.extend({"model": name, "repeat": i+1, **metrics(data, dev, row)}
                      for i, row in enumerate(predictions))
    pd.DataFrame(nested).to_csv(OUT / f"{key}_nested.csv", index=False)
    mean = screening.groupby(["model", "configuration"]).mean(numeric_only=True)
    winners = []
    for model in models:
        rows = mean.loc[model].sort_values(["domain_balanced", "accuracy"], ascending=False)
        winners.append(next(spec for spec in bank if "|".join(map(str, spec)) == rows.index[0]))
    frozen.write_text(json.dumps({"winners": winners}, indent=2), encoding="utf-8")
    print(pd.DataFrame(nested).groupby("model").mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
