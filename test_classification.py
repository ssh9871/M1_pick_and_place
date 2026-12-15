# 저장된 최종 분류기로 공통 테스트의 예측과 오분류 집계를 만든다.
import pickle

import pandas as pd

from classify import FINAL_MODEL, METHOD, metrics, predict_episodes
from classification_selection import explain_selected, predict_selected
from preprocess import CLASSIFICATION_RESULTS, DOMAIN, KEY, QUALITY_COLUMNS, episode_quality, read_test


def main():
    with FINAL_MODEL.open("rb") as source:
        saved = pickle.load(source)
    test = read_test(saved["development_ids"])
    if "columns" in saved:
        predictions = predict_selected(saved, test).join(explain_selected(saved, test))
        observed = ["duration_seconds", "release_arm_speed", "release_wrist_speed",
                    "release_wrist_acceleration", "release_wrist_opening_overlap"]
        predictions = predictions.join(test[QUALITY_COLUMNS + observed])
        predictions["quality_flag"] = episode_quality(test)
        pca = saved["estimator"].named_steps.get("pca")
        model_name, n_components = saved["candidate"], pca.n_components_ if pca else 0
    else:
        predictions = predict_episodes(saved["estimator"], saved["scaler"], saved["pca"], test)
        model_name, n_components = METHOD, saved["pca"].n_components_
    predictions["baseline_prediction"] = predictions[DOMAIN].map(saved["majority_labels"])
    assert predictions[KEY].equals(test[KEY]) and predictions["baseline_prediction"].notna().all()
    rows = []
    for domain, group in [("all", predictions), *predictions.groupby(DOMAIN)]:
        baseline = metrics(group.assign(prediction=group["baseline_prediction"]))
        rows.append({"domain": domain, "model": model_name, "pca_components": n_components,
                     **metrics(group),
                     "baseline_accuracy": baseline["accuracy"],
                     "baseline_balanced_accuracy": baseline["balanced_accuracy"]})
    summary = pd.DataFrame(rows)
    predictions.to_csv(CLASSIFICATION_RESULTS / "classification_test.csv", index=False)
    summary.to_csv(CLASSIFICATION_RESULTS / "classification_test_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
