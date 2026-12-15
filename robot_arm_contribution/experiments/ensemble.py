"""Check whether different feature assumptions give complementary predictions."""
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

from benchmark import metrics
from representations import SOURCE, load
from stress_test import OUT, fit_and_predict, prepare


VOTERS = ("pair_rbf", "pair_qda", "contrast_projected_logistic")


def evaluate(data, arrays, train, test, seed):
    variants = (*VOTERS, "tree_reference")
    predictions = {name: fit_and_predict(name, data, arrays, train, test, seed) for name in variants}
    successful_votes = sum(predictions[name] == "success" for name in VOTERS)
    predictions["three_model_vote"] = np.where(successful_votes >= 2, "success", "fail")
    return predictions


def main():
    data, arrays = load()
    arrays = prepare(arrays)
    history = pd.read_csv(SOURCE / "results/classification/classification_split_sensitivity.csv")
    resplits = []
    for split in history.itertuples():
        mask = data.episode_key.isin(split.test_episode_keys.split("|")).to_numpy()
        train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
        predictions = evaluate(data, arrays, train, test, split.seed)
        for name, predicted in predictions.items():
            resplits.append({"seed": split.seed, "model": name, **metrics(data, test, predicted)})
        if split.seed == 42:
            development = train
            detail = data.iloc[test][["episode_key", "domain", "label"]].assign(**predictions)
            detail.to_csv(OUT / "ensemble_reference_predictions.csv", index=False)
    pd.DataFrame(resplits).to_csv(OUT / "ensemble_resplits.csv", index=False)

    nested = []
    grouping = (data.domain + "/" + data.label).iloc[development]
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=371)
    for fold, (train_rows, test_rows) in enumerate(outer.split(development, grouping)):
        train, test = development[train_rows], development[test_rows]
        predictions = evaluate(data, arrays, train, test, 941 + fold)
        for name, predicted in predictions.items():
            nested.extend({"repeat": fold // 5, "model": name, "index": index, "prediction": label}
                          for index, label in zip(test, predicted))
    nested = pd.DataFrame(nested)
    scores = [{"repeat": repeat, "model": name,
               **metrics(data, group["index"].to_numpy(), group.prediction.to_numpy())}
              for (repeat, name), group in nested.groupby(["repeat", "model"])]
    pd.DataFrame(scores).to_csv(OUT / "ensemble_nested_repeats.csv", index=False)


if __name__ == "__main__":
    main()
