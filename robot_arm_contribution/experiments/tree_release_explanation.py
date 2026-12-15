"""Attribute and audit the release-window override on the exact paired splits."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

from benchmark import OUT, metrics
from conditional_tree_blend import components
from representations import SOURCE, TEMPO
from shared_domain_rule import fit_worst_domain
from video_release_check import FEATURES, HAND, MOTION, POSE


def fitted_parts(values, y, domain, train, test):
    scaler = StandardScaler().fit(values[train])
    training = scaler.transform(values[train]).clip(-6,6)
    evaluated = scaler.transform(values[test]).clip(-6,6)
    weight = fit_worst_domain(training, y[train], domain[train])
    # Positive terms in this representation move the score toward failure.
    return -evaluated*weight[:-1], -weight[-1], -weight[:-1], scaler.mean_


def main():
    p = SOURCE / "results/preprocessing"
    dev, ref = pd.read_csv(p/"features.csv"), pd.read_csv(p/"test_features.csv")
    data = pd.concat([dev, ref], ignore_index=True)
    x = data[TEMPO].to_numpy()
    contrast = (data.motion_early_arm-data.elapsed_middle_wrist).to_numpy()[:,None]
    y, domain = data.label.eq("success").to_numpy(), data.domain.to_numpy()
    inputs = pd.read_csv(OUT/"video_release_csv_features.csv").query("anchor=='sustained_csv'").set_index("episode_key")
    ordered = inputs.loc[data.episode_key]
    values = ordered[FEATURES].to_numpy()
    types = {name: stage for stage, cols in (("pose", POSE), ("motion", MOTION), ("hand", HAND)) for name in cols}
    changes = pd.read_csv(OUT/"tree_secondary_condition_changes.csv").query("model=='near_release_fail' and stage!='development'")
    splits = pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    decomposition, evaluated, scored, group_effects = [], [], [], []

    for split in splits.itertuples():
        stage = "reference" if split.seed==42 else "resplits"
        mask = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
        point, _, distance, _ = components(x, contrast, y, domain, train, test)
        baseline = point>.5
        close = distance<=.1
        parts, constant, coefficients, centers = fitted_parts(values,y,domain,train,test)
        fail_score = parts.sum(axis=1)+constant
        changed = baseline & close & (fail_score>=0)
        expected = changes.loc[changes.repeat.eq(split.seed),"episode_key"]
        assert set(data.episode_key.iloc[test[changed]])==set(expected)
        for j in np.flatnonzero(changed):
            idx = test[j]
            key = data.episode_key.iloc[idx]
            evaluated.append(dict(stage=stage, seed=split.seed, episode_key=key, domain=domain[idx],
                                  actual=data.label.iloc[idx], correct=not y[idx],
                                  arm_early=x[idx,TEMPO.index("motion_early_arm")],
                                  wrist_mid=x[idx,TEMPO.index("elapsed_middle_wrist")],
                                  tree_p_success=point[j], near_split_iqr=distance[j],
                                  release_seconds=ordered.seconds.iloc[idx], release_failure_score=expit(fail_score[j]),
                                  intercept_fail_logit=constant, fail_logit=fail_score[j]))
            for k,name in enumerate(FEATURES):
                decomposition.append(dict(stage=stage, seed=split.seed, episode_key=key, domain=domain[idx],
                                          actual=data.label.iloc[idx], family=types[name], feature=name,
                                          raw=values[idx,k], training_mean=centers[k],
                                          coefficient=coefficients[k], fail_logit_contribution=parts[j,k],
                                          removing_term_flips=(fail_score[j] - parts[j,k] < 0)))
            for family in ("pose","motion","hand"):
                portion=parts[j,[types[name]==family for name in FEATURES]].sum()
                group_effects.append(dict(stage=stage,seed=split.seed,episode_key=key,domain=domain[idx],
                                          actual=data.label.iloc[idx],family=family,fail_logit_contribution=portion,
                                          removing_terms_flips=(fail_score[j]-portion<0)))
        for name, included in (("tree", []), ("full", FEATURES),
                               ("drop_pose", MOTION+HAND), ("drop_motion", POSE+HAND), ("drop_hand", POSE+MOTION)):
            if name=="tree":
                flip = np.zeros(len(test),dtype=bool)
            elif name=="full":
                flip = changed
            else:
                kept = [FEATURES.index(f) for f in included]
                p2,b2,_,_ = fitted_parts(values[:,kept],y,domain,train,test)
                flip = baseline & close & (p2.sum(axis=1)+b2>=0)
            predicted=np.where(baseline & ~flip,"success","fail")
            scored.append(dict(stage=stage,seed=split.seed,model=name,added_failure=int((flip & ~y[test]).sum()),
                               new_alarm=int((flip & y[test]).sum()), **metrics(data,test,predicted)))

    results = pd.DataFrame(evaluated)
    terms = pd.DataFrame(decomposition)
    family = pd.DataFrame(group_effects)
    scores = pd.DataFrame(scored)
    results.to_csv(OUT/"tree_release_changed_case_scores.csv",index=False)
    terms.to_csv(OUT/"tree_release_feature_contributions.csv",index=False)
    family.to_csv(OUT/"tree_release_feature_family_contributions.csv",index=False)
    scores.to_csv(OUT/"tree_release_feature_ablation.csv",index=False)
    print(scores.groupby(["stage","model"])[["accuracy","fail_recall","added_failure","new_alarm"]].mean().round(4).to_string())
    print(terms[terms.stage.eq("reference")][["episode_key","feature","raw","training_mean","fail_logit_contribution","removing_term_flips"]]
          .sort_values("fail_logit_contribution",ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
