"""Blend a common CSV score into an uncertain tree, selecting rules inside each split."""
import os
from dataclasses import dataclass
from itertools import product

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from representations import SOURCE, TEMPO
from shared_domain_rule import worst_domain


@dataclass(frozen=True)
class Rule:
    gate: str
    threshold: float
    weight: float
    direction: str

    @property
    def name(self):
        return f"{self.gate}|{self.threshold:g}|{self.weight:g}|{self.direction}"


GATES = [*(('leaf', value) for value in (.6, .7, .75, .8)),
         *(('distance', value) for value in (.05, .1, .2)), ("wilson", .5)]
RULES = [Rule("tree", 0., 0., "both")] + [Rule(gate, threshold, weight, direction)
         for (gate, threshold), weight, direction in product(GATES, (.5, .75, 1.), ("both", "fail_only"))]


def components(x, contrast, truth, domain, train, test):
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=42).fit(x[train], truth[train])
    v = x[test]
    tree_score = tree.predict_proba(v)[:, 1]
    scaler = StandardScaler().fit(contrast[train])
    common_score = worst_domain(scaler.transform(contrast[train]).clip(-6, 6), truth[train], domain[train],
                                scaler.transform(contrast[test]).clip(-6, 6))

    path = tree.decision_path(v).toarray().astype(bool)
    split = tree.tree_.feature >= 0
    if split.any():
        j = tree.tree_.feature[split]
        iqr = np.maximum(np.ptp(np.quantile(x[train][:, j], [.25, .75], axis=0), axis=0), 1e-8)
        distances = np.abs(v[:, j] - tree.tree_.threshold[split]) / iqr
        nearest = np.where(path[:, split], distances, np.inf).min(axis=1)
    else:
        nearest = np.full(len(test), np.inf)
    count = tree.tree_.n_node_samples[tree.apply(v)]
    return tree_score, common_score, nearest, count


def apply_rules(tree, common, nearest, count):
    confidences = np.maximum(tree, 1-tree)
    point = tree > .5
    z = 1.96
    midpoint = (tree + z*z/(2*count)) / (1 + z*z/count)
    spread = z*np.sqrt(tree*(1-tree)/count + z*z/(4*count**2)) / (1 + z*z/count)
    predictions, gates = [], []
    for rule in RULES:
        if rule.gate == "tree":
            mask = np.zeros(len(tree), dtype=bool)
        elif rule.gate == "leaf":
            mask = confidences <= rule.threshold + 1e-12
        elif rule.gate == "distance":
            mask = nearest <= rule.threshold
        else:
            mask = (midpoint-spread <= .5) & (midpoint+spread >= .5)
        if rule.direction == "fail_only":
            mask = mask & point & (common <= .5)
        score = np.where(mask, (1-rule.weight)*tree + rule.weight*common, tree)
        predicted = score > .5
        assert np.array_equal(predicted[~mask], point[~mask])
        predictions.append(predicted)
        gates.append(mask)
    return np.column_stack(predictions), np.column_stack(gates)


def choose_rules(x, contrast, y, domain, strata, train, seed):
    inner = RepeatedStratifiedKFold(n_splits=4, n_repeats=2, random_state=seed)
    results, gates, labels = [], [], []
    for fitting, held in inner.split(train, strata[train]):
        indices = train[held]
        pred, gate = apply_rules(*components(x, contrast, y, domain, train[fitting], indices))
        results.append(pred)
        gates.append(gate)
        labels.append(y[indices])
    pred, checked, truth = np.concatenate(results), np.concatenate(gates), np.concatenate(labels)
    correct = (pred == truth[:, None]).sum(axis=0)
    fails_seen = (~pred[~truth]).sum(axis=0)
    eligible = np.flatnonzero((correct >= correct[0]) & (fails_seen >= fails_seen[0]))
    changed = (pred != pred[:, :1]).sum(axis=0)
    gated = checked.sum(axis=0)
    acc_first = max(eligible, key=lambda i: (correct[i], fails_seen[i], -changed[i], -gated[i]))
    fail_first = max(eligible, key=lambda i: (fails_seen[i], correct[i], -changed[i], -gated[i]))
    return int(acc_first), int(fail_first)


def main():
    root = SOURCE / "results/preprocessing"
    dev, ref = pd.read_csv(root/"features.csv"), pd.read_csv(root/"test_features.csv")
    cases = pd.concat([dev, ref], ignore_index=True)
    x = cases[TEMPO].to_numpy()
    contrast = (cases.motion_early_arm - cases.elapsed_middle_wrist).to_numpy()[:, None]
    y = cases.label.eq("success").to_numpy()
    domain = cases.domain.to_numpy()
    strata = (cases.domain + "/" + cases.label).to_numpy()
    development, reference = np.arange(len(dev)), np.arange(len(dev), len(cases))
    scores, fold_choices, case_rows, changes = [], [], [], []
    aliases = [r.name for r in RULES] + ["guard_accuracy_first", "guard_failure_first"]
    dev_predictions, dev_gates = [], []

    def evaluate(stage, repeat, fold, train, test, seed):
        assert not np.intersect1d(train, test).size
        tree, common, distance, count = components(x, contrast, y, domain, train, test)
        pred, gate = apply_rules(tree, common, distance, count)
        selected = choose_rules(x, contrast, y, domain, strata, train, seed)
        pred, gate = np.column_stack([pred, pred[:, selected]]), np.column_stack([gate, gate[:, selected]])
        fold_choices.append(dict(stage=stage, repeat=repeat, fold=fold,
                                 accuracy_first=RULES[selected[0]].name, failure_first=RULES[selected[1]].name))
        if stage == "development":
            dev_predictions.extend(zip([repeat]*len(test), test, pred))
            dev_gates.extend(zip([repeat]*len(test), test, gate))
        else:
            record(stage, repeat, test, pred, gate)
        if stage == "reference":
            for j, index in enumerate(test):
                row = dict(episode_key=cases.episode_key.iloc[index], domain=domain[index], label=cases.label.iloc[index],
                           tree_p_success=tree[j], common_p_success=common[j], nearest_split_iqr=distance[j], leaf_size=count[j])
                row.update({name: ("success" if pred[j,k] else "fail") for k, name in enumerate(aliases)})
                case_rows.append(row)

    def record(stage, repeat, indices, pred, gate):
        actual = y[indices]
        base = pred[:, 0]
        for name, values, routed in zip(aliases, pred.T, gate.T):
            if stage != "development":
                for position in np.flatnonzero(values != base):
                    index = indices[position]
                    changes.append(dict(stage=stage, repeat=repeat, policy=name,
                                        episode_key=cases.episode_key.iloc[index], domain=domain[index],
                                        actual=cases.label.iloc[index], old="success" if base[position] else "fail",
                                        new="success" if values[position] else "fail",
                                        fixed=bool(values[position] == actual[position])))
            scores.append(dict(stage=stage, repeat=repeat, policy=name, gated=int(routed.sum()),
                               changed=int((values != base).sum()),
                               fixed_errors=int(((values == actual) & (base != actual)).sum()),
                               new_errors=int(((values != actual) & (base == actual)).sum()),
                               gained_failures=int((~actual & ~values & base).sum()),
                               lost_failures=int((~actual & values & ~base).sum()),
                               **metrics(cases, indices, np.where(values, "success", "fail"))))

    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=8, random_state=3616)
    for k, (train, test) in enumerate(outer.split(development, strata[development])):
        evaluate("development", k//5, k%5, train, test, 7600+k)
    for k in range(8):
        group = [(idx, pred) for repeat, idx, pred in dev_predictions if repeat == k]
        gates = [(idx, gate) for repeat, idx, gate in dev_gates if repeat == k]
        indices = np.array([i for i, _ in group])
        assert len(indices)==len(dev) and len(np.unique(indices))==len(dev)
        assert np.array_equal(indices, [i for i,_ in gates])
        record("development", k, indices, np.stack([v for _,v in group]), np.stack([v for _,v in gates]))
    evaluate("reference", 42, 0, development, reference, 42)
    history = pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    for split in history.itertuples():
        if split.seed!=42:
            held = cases.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            evaluate("resplits", split.seed, 0, np.flatnonzero(~held), np.flatnonzero(held), split.seed)
    table = pd.DataFrame(scores)
    table.to_csv(OUT/"conditional_tree_blend_metrics.csv", index=False)
    pd.DataFrame(fold_choices).to_csv(OUT/"conditional_tree_blend_chosen_rules.csv", index=False)
    pd.DataFrame(case_rows).to_csv(OUT/"conditional_tree_blend_reference_cases.csv", index=False)
    pd.DataFrame(changes).to_csv(OUT/"conditional_tree_blend_changes.csv", index=False)
    keys = [aliases[0], *aliases[-2:], "leaf|0.7|0.75|both", "distance|0.1|0.75|both"]
    print(table[table.policy.isin(keys)].groupby(["stage","policy"])[["accuracy","fail_recall","gated","changed"]]
          .mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
