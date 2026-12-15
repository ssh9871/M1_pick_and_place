"""Compare fixed conditions for selectively overriding a shallow robot classifier."""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from benchmark import OUT, metrics
from conditional_tree_blend import components
from representations import SOURCE, TEMPO
from shared_domain_rule import worst_domain
from video_release_check import FEATURES


def bootstrap_votes(x, y, group, train, test, seed):
    rng = np.random.default_rng(seed)
    blocks = [train[group[train] == name] for name in np.unique(group[train])]
    v = x[test]
    votes = []
    for _ in range(31):
        indices = np.concatenate([rng.choice(g, len(g), replace=True) for g in blocks])
        model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=42)
        votes.append(model.fit(x[indices], y[indices]).predict(v))
    return np.asarray(votes).mean(axis=0)


def release_scores(place, y, domain, train, test):
    scaler = StandardScaler().fit(place[train])
    return worst_domain(scaler.transform(place[train]).clip(-6,6), y[train], domain[train],
                        scaler.transform(place[test]).clip(-6,6))


def compare(tempos, contrast, place, y, domain, group, train, test, seed):
    score, common, distance, _ = components(tempos, contrast, y, domain, train, test)
    release = release_scores(place, y, domain, train, test)
    votes = bootstrap_votes(tempos, y, group, train, test, seed)
    baseline = score > .5
    close = distance <= .1
    possible_fail = baseline & close & (common <= .5)
    possible_success = ~baseline & close & (common >= .55)
    quiet = (votes >= .40) & (votes <= .60)
    return {
        "tree": baseline,
        "near_common_fail": baseline & ~possible_fail,
        "near_common_clear_fail": baseline & ~(possible_fail & (common <= .47)),
        "near_release_fail": baseline & ~(baseline & close & (release <= .5)),
        "near_agreement_fail": baseline & ~(possible_fail & (release <= .5)),
        "uncertain_vote_common_fail": baseline & ~(baseline & quiet & (common <= .5)),
        "near_unstable_common_fail": baseline & ~(possible_fail & (votes <= .60)),
        "near_common_success": baseline | possible_success,
        "near_two_way": (baseline & ~possible_fail) | possible_success,
        "near_two_way_agreement": (baseline & ~(possible_fail & (release <= .5))) |
                                  (possible_success & (release >= .5)),
        "bootstrap_majority": votes > .5,
    }


def main():
    root = SOURCE / "results/preprocessing"
    dev, ref = pd.read_csv(root/"features.csv"), pd.read_csv(root/"test_features.csv")
    data = pd.concat([dev, ref], ignore_index=True)
    tempo = data[TEMPO].to_numpy()
    contrast = (data.motion_early_arm-data.elapsed_middle_wrist).to_numpy()[:,None]
    candidates = pd.read_csv(OUT/"video_release_csv_features.csv")
    csv_release = candidates.loc[candidates.anchor.eq("sustained_csv")].set_index("episode_key")
    place = csv_release.loc[data.episode_key, FEATURES].to_numpy()
    assert np.isfinite(place).all()
    y, domain = data.label.eq("success").to_numpy(), data.domain.to_numpy()
    strata = (data.domain + "/" + data.label).to_numpy()
    development, reference = np.arange(len(dev)), np.arange(len(dev), len(data))
    scores, development_predictions, changes = [], [], []

    def score(stage, repeat, indices, predictions, baseline, name):
        predicted = np.where(predictions,"success","fail")
        updated = predictions != baseline
        target = y[indices]
        scores.append(dict(stage=stage, repeat=repeat, model=name, changed=int(updated.sum()),
                           fixed=int((updated & (predictions == target)).sum()),
                           new_error=int((updated & (predictions != target)).sum()),
                           **metrics(data, indices, predicted)))
        for j in np.flatnonzero(updated):
            index = indices[j]
            changes.append(dict(stage=stage, repeat=repeat, model=name, episode_key=data.episode_key.iloc[index],
                                label=data.label.iloc[index], prediction=predicted[j], fixed=predictions[j]==target[j]))

    def evaluate(stage, repeat, train, test, seed):
        assert not np.intersect1d(train, test).size
        pred = compare(tempo, contrast, place, y, domain, strata, train, test, seed)
        for name, guess in pred.items():
            if stage == "development":
                development_predictions.extend((repeat, name, i, v, old) for i,v,old in zip(test,guess,pred["tree"]))
            else:
                score(stage, repeat, test, guess, pred["tree"], name)

    dev_split = RepeatedStratifiedKFold(n_splits=5, n_repeats=8, random_state=3616)
    for fold,(train,test) in enumerate(dev_split.split(development,strata[development])):
        evaluate("development",fold//5,train,test,6100+fold)
    computed = pd.DataFrame(development_predictions, columns=["repeat","model","index","prediction","baseline"])
    for (repeat,name), part in computed.groupby(["repeat","model"]):
        assert part["index"].nunique()==len(development)
        score("development",repeat,part["index"].to_numpy(),part.prediction.to_numpy(),part.baseline.to_numpy(),name)
    evaluate("reference",42,development,reference,42)
    history=pd.read_csv(SOURCE/"results/classification/classification_split_sensitivity.csv")
    for split in history.itertuples():
        if split.seed!=42:
            hold=data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
            evaluate("resplits",split.seed,np.flatnonzero(~hold),np.flatnonzero(hold),split.seed)
    result=pd.DataFrame(scores)
    result.to_csv(OUT/"tree_secondary_condition_metrics.csv",index=False)
    pd.DataFrame(changes).to_csv(OUT/"tree_secondary_condition_changes.csv",index=False)
    print(result.groupby(["stage","model"])[["accuracy","fail_recall","success_recall","changed","fixed","new_error"]]
          .mean().round(4).to_string(),flush=True)


if __name__ == "__main__":
    main()
