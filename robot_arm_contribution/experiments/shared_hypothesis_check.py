"""Screen directional hypotheses in both domains and validate a shared-feature model."""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO

# Positive after orientation means the stated hypothesis expects more failures.
HYPOTHESES = {
    "motion_early_arm": 1,
    "elapsed_middle_wrist": -1,
    "carry_grip_variation": 1,
    "opening_episodes": 1,
    "release_wrist_braking": 1,
    "release_arm_braking": 1,
    "release_tilt_relative_speed": 1,
    "release_wrist_opening_overlap": 1,
    "release_opening_speed": 1,
    "post_release_arm_speed_ratio": 1,
}
NAMES = list(HYPOTHESES)
PAIR = ["motion_early_arm", "elapsed_middle_wrist"]
DOMAINS = ("real", "sim")
CONTRAST = "early_arm_minus_middle_wrist"


def domain_ranks(data, domain):
    rows = data[data.domain.eq(domain)]
    return rankdata(rows[NAMES].to_numpy() * np.array(list(HYPOTHESES.values())), axis=0), rows.label.eq("fail").to_numpy()


def rank_auc(ranks, failed):
    positive = np.count_nonzero(failed)
    return (ranks[failed].sum(0) - positive * (positive + 1) / 2) / (positive * (len(failed) - positive))


def common_auc(data):
    values = {domain: rank_auc(*domain_ranks(data, domain)) for domain in DOMAINS}
    table = pd.DataFrame(values, index=NAMES)
    return table.assign(common_score=table.min(axis=1)).sort_values("common_score", ascending=False, kind="stable")


def select(data):
    ranked = common_auc(data)
    selected = ranked.index[ranked.common_score.ge(.55)].tolist()[:2]
    return selected or [ranked.index[0]]


def screen(development, reference):
    train = common_auc(development)
    holdout = common_auc(reference)
    rng = np.random.default_rng(9302)
    inputs = [domain_ranks(development, domain) for domain in DOMAINS]
    null = np.array([[rank_auc(rank, rng.permutation(labels)) for rank, labels in inputs] for _ in range(2999)])
    for i, domain in enumerate(DOMAINS):
        observed = train.loc[NAMES, domain].to_numpy()
        p = (1 + np.count_nonzero(null[:, i, :] >= observed - 1e-12, axis=0)) / (len(null) + 1)
        train[f"p_{domain}"] = pd.Series(p, index=NAMES)
    train["p_both_bonferroni"] = (train[["p_real", "p_sim"]].max(axis=1) * len(NAMES)).clip(upper=1)
    for domain in DOMAINS:
        train[f"reference_{domain}"] = holdout[domain]
    train["orientation"] = pd.Series(HYPOTHESES)
    train.rename_axis("feature").to_csv(OUT / "shared_hypothesis_effects.csv")
    for domain in DOMAINS:
        cases = development[development.domain.eq(domain)]
        print(domain, cases.groupby("label")[select(development)].median().round(4).to_dict(), flush=True)
    print(train.round(3).to_string(), flush=True)
    rows = []
    for stage, data in (("development", development), ("reference", reference)):
        for domain in DOMAINS:
            group = data[data.domain.eq(domain)]
            y = group.label.eq("fail").to_numpy()
            scores = group[CONTRAST].to_numpy()
            rows.append(dict(stage=stage, domain=domain, auc=rank_auc(rankdata(scores), y),
                             median_failure=np.median(scores[y]), median_success=np.median(scores[~y])))
    contrast = pd.DataFrame(rows)
    contrast.to_csv(OUT / "shared_hypothesis_contrast.csv", index=False)
    print(contrast.round(4).to_string(index=False), flush=True)


def predict(train, test):
    predicted = {}
    for name, columns in (("current_tree", TEMPO), ("tree_plus_contrast", [*TEMPO, CONTRAST])):
        tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=5, random_state=42)
        guess = tree.fit(train[columns], train.label).predict(test[columns])
        predicted[name] = (guess, ";".join(columns))
    common = select(train)
    variants = {"shared": common, "prior_pair": PAIR, "shared_plus_prior": list(dict.fromkeys([*PAIR, *common])),
                "early_arm_wrist_contrast": [CONTRAST]}
    for name, columns in variants.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        guess = model.fit(train[columns], train.label).predict(test[columns])
        predicted[name] = (guess, ";".join(columns))
    return predicted


def main():
    root = SOURCE / "results/preprocessing"
    dev = pd.read_csv(root / "features.csv").copy()
    ref = pd.read_csv(root / "test_features.csv").copy()
    assert dev[NAMES].notna().all().all() and ref[NAMES].notna().all().all()
    for dataset in (dev, ref):
        dataset[CONTRAST] = dataset[PAIR[0]] - dataset[PAIR[1]]
    screen(dev, ref)
    both = pd.concat((dev, ref), ignore_index=True)
    strata = dev.domain + "/" + dev.label
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2205)
    scores, predictions = [], []
    for fold, (train, test) in enumerate(cv.split(dev, strata)):
        for name, (guess, columns) in predict(dev.iloc[train], dev.iloc[test]).items():
            predictions.extend(dict(repeat=fold // 5, model=name, row=row, predicted=value, inputs=columns)
                               for row, value in zip(test, guess))
    preds = pd.DataFrame(predictions)
    for (repeat, name), cases in preds.groupby(["repeat", "model"]):
        scores.append(dict(stage="development", repeat=repeat, model=name,
                           **metrics(dev, cases.row.to_numpy(), cases.predicted.to_numpy())))
    for name, (guess, columns) in predict(dev, ref).items():
        scores.append(dict(stage="reference", repeat=0, model=name, features=columns,
                           **metrics(both, np.arange(len(dev), len(both)), guess)))
    history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
    for split in history.itertuples():
        if split.seed == 42:
            continue
        is_test = both.episode_key.isin(split.test_episode_keys.split("|"))
        train, test = both.loc[~is_test], both.loc[is_test]
        for name, (guess, columns) in predict(train, test).items():
            scores.append(dict(stage="resplit", repeat=split.seed, model=name, features=columns,
                               **metrics(both, test.index, guess)))
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / "shared_hypothesis_models.csv", index=False)
    preds.to_csv(OUT / "shared_hypothesis_cv_predictions.csv", index=False)
    print(scores.groupby(["stage", "model"])[["accuracy", "domain_balanced", "real_balanced", "sim_balanced", "fail_correct"]]
          .mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
