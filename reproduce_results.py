"""Reproduce the numerical results of the problem-solving report."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

import grasp_ward_experiment as grasp
from classification_selection import candidates, compare, fit_candidate, split_scores
from classify import strata
from motion_cluster_search import composition, fit_assign, transform
from placement_quality_experiment import SCORE, measure_episode
from preprocess import CLASSIFICATION_RESULTS, CLUSTERING_RESULTS, DOMAIN, ID, KEY, LABEL, PREPROCESSING_RESULTS, SEED


def verify_tree(development, test):
    available = candidates(development)
    choices = {f"tempo_tree_{depth}/original": available[f"tempo_tree_{depth}/original"] for depth in (1, 2, 3)}
    report = compare(development, choices, None, splits=5, repeats=5, seed=SEED).set_index("candidate")
    reference = pd.read_csv(CLASSIFICATION_RESULTS / "selection_candidates.csv").set_index("candidate")
    metrics = ["accuracy", "domain_balanced_accuracy"]
    np.testing.assert_allclose(report[metrics], reference.loc[report.index, metrics])
    for name, spec in choices.items():
        columns, _, _ = spec
        model, _ = fit_candidate(spec, development, None)
        prediction = model.predict(test[columns].to_numpy())
        scores = split_scores(test, prediction)
        print(f"{name}: CV {report.loc[name, 'accuracy']:.1%}, test {scores['accuracy']:.1%}")
    selected = choices["tempo_tree_2/original"]
    columns = selected[0]
    model, _ = fit_candidate(selected, development, None)
    predicted = model.predict(test[columns].to_numpy())
    expected = pd.read_csv(CLASSIFICATION_RESULTS / "classification_test.csv").set_index(KEY).loc[test[KEY]]
    np.testing.assert_array_equal(predicted, expected.prediction)

    episodes = pd.concat([development, test], ignore_index=True).sort_values([DOMAIN, ID])
    splits = pd.read_csv(CLASSIFICATION_RESULTS / "classification_split_sensitivity.csv")
    reproduced = []
    for split in splits.itertuples(index=False):
        held = episodes[KEY].isin(split.test_episode_keys.split("|"))
        replica, _ = fit_candidate(selected, episodes.loc[~held], None)
        correct = (replica.predict(episodes.loc[held, columns].to_numpy()) == episodes.loc[held, LABEL]).sum()
        reproduced.append(correct)
    np.testing.assert_array_equal(reproduced, splits.correct)
    print(f"Tree split sensitivity: {len(splits)} stored splits verified")
    return predicted


def verify_grasp(development, test):
    dev, held = [pd.concat([frame, pd.DataFrame([grasp.measure(row) for row in frame.to_dict("records")])], axis=1)
                 for frame in (development, test)]
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(dev, strata(dev)))
    ranking = grasp.rank_candidates(dev, folds)
    _, assignments, _ = grasp.evaluate(dev, held, ranking)
    method = f"{ranking.iloc[0].features}/{ranking.iloc[0].scaling}"
    assert method == "relative_wrist_pose/pooled_z"
    expected = pd.read_csv(CLUSTERING_RESULTS / "pre_grasp" / "test_assignments.csv")
    expected = expected[expected.method.eq(method)].set_index(KEY).loc[test[KEY], "cluster"]
    np.testing.assert_array_equal(assignments[assignments.method.eq(method)].cluster, expected)
    print(f"Pre-grasp Ward: {method}, {len(expected)} assignments verified")


def verify_release(development, test, prediction):
    from evaluate_episodes import MOTION_TYPES, RELEASE_QUALITY

    columns = ["release_arm_braking", "release_wrist_braking"]
    x, y, _ = transform(development, test, columns, "pooled_quantile")
    labels, assigned, _ = fit_assign(x, y, "ward", 2)
    motion = pd.Series([measure_episode(row)[SCORE] for row in development.to_dict("records")])
    awarded = motion.groupby(labels).median().loc[assigned].to_numpy()
    quality = np.asarray(RELEASE_QUALITY)[assigned]
    scores = 90 * (prediction == "success") + 10 * quality
    source = CLUSTERING_RESULTS / "motion_search" / "video_review" / "ward_video_observations.csv"
    expected = pd.read_csv(source).set_index(KEY).loc[test[KEY]]
    np.testing.assert_array_equal(assigned, expected.cluster)
    np.testing.assert_allclose(awarded, expected.score)
    np.testing.assert_array_equal(np.asarray(MOTION_TYPES)[assigned], expected.motion_type)
    np.testing.assert_allclose(scores, expected.example_episode_score)

    splits = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    partitions, checks = [], []
    for train, _ in splits.split(development, strata(development)):
        subset = development.iloc[train]
        x, y, _ = transform(subset, development, columns, "pooled_quantile")
        fit, whole, _ = fit_assign(x, y, "ward", 2)
        partitions.append(whole)
        checks.append(composition(subset[DOMAIN].to_numpy(), fit))
    ari = np.median([adjusted_rand_score(partitions[0], part) for part in partitions[1:]])
    print(f"Pre-release Ward: {sum(mixed for _, _, _, mixed in checks)}/{len(checks)} mixed training folds, "
          f"median ARI {ari:.2f}")
    print(expected[["prediction", "motion_type", "example_episode_score"]].to_string())


def main():
    development = pd.read_csv(PREPROCESSING_RESULTS / "features.csv")
    test = pd.read_csv(PREPROCESSING_RESULTS / "test_features.csv")
    assert (len(development), len(test)) == (72, 19)
    with threadpool_limits(limits=1):
        prediction = verify_tree(development, test)
        verify_grasp(development, test)
        verify_release(development, test, prediction)


if __name__ == "__main__":
    main()
