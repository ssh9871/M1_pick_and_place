"""Check whether the second tree split is useful under mixed-domain support."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO

WRIST = "elapsed_middle_wrist"


def impurity(labels):
    share = np.mean(labels == "fail")
    return len(labels) * 2 * share * (1 - share)


def supported_wrist_split(root, train, test):
    prediction = root.predict(test[TEMPO])
    train_nodes = root.apply(train[TEMPO])
    test_nodes = root.apply(test[TEMPO])
    right = root.tree_.children_right[0]
    if right < 0:
        return prediction, np.nan
    d = train.iloc[np.flatnonzero(train_nodes == right)]
    x = d[WRIST].to_numpy()
    domain = d.domain.to_numpy()
    labels = d.label.to_numpy()
    values = np.unique(x)
    cuts = (values[:-1] + values[1:]) / 2
    best = None
    lowest = impurity(labels)
    for cut in cuts:
        lower = x <= cut
        if min(lower.sum(), (~lower).sum()) < 5:
            continue
        if min(np.count_nonzero(side & (domain == environment))
               for side in (lower, ~lower) for environment in ("real", "sim")) < 2:
            continue
        cost = impurity(labels[lower]) + impurity(labels[~lower])
        if cost < lowest:
            lowest = cost
            best = (cut, lower)
    if best is None:
        return prediction, np.nan
    cut, lower = best
    for fit_side, predict_side in ((lower, test[WRIST] <= cut), (~lower, test[WRIST] > cut)):
        group = labels[fit_side]
        prediction[(test_nodes == right) & predict_side.to_numpy()] = (
            "fail" if np.count_nonzero(group == "fail") >= len(group) / 2 else "success")
    return prediction, cut


def main():
    root = SOURCE / "results/preprocessing"
    data = pd.concat([pd.read_csv(root / "features.csv"), pd.read_csv(root / "test_features.csv")], ignore_index=True)
    splits = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
    rows = []
    for split in splits.itertuples():
        hold = data.episode_key.isin(split.test_episode_keys.split("|"))
        train, test = data.loc[~hold], data.loc[hold]
        models = {"current": (2, 5), "first_node_only": (1, 5), "min_leaf_10": (2, 10)}
        for name, (depth, size) in models.items():
            clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=size, random_state=42)
            clf.fit(train[TEMPO], train.label)
            rows.append(dict(seed=split.seed, model=name, root=clf.tree_.threshold[0],
                             root_feature=TEMPO[clf.tree_.feature[0]],
                             **metrics(data, test.index, clf.predict(test[TEMPO]))))
            if name == "first_node_only":
                predicted, wrist_cut = supported_wrist_split(clf, train, test)
                rows.append(dict(seed=split.seed, model="wrist_with_both_domains", root=clf.tree_.threshold[0],
                                 root_feature=TEMPO[clf.tree_.feature[0]], wrist_cut=wrist_cut,
                                 **metrics(data, test.index, predicted)))
    pd.DataFrame(rows).to_csv(OUT / "tree_node_check.csv", index=False)


if __name__ == "__main__":
    main()
