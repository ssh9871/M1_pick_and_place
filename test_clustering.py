# 공통 테스트 에피소드를 선택된 군집의 평균 중심에 배정한다.
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

from cluster import (
    FINAL_CLUSTERS, OPENING_TIME, both_sources_use_both_clusters, cluster_distances,
    cluster_values, measure_opening_times, opening_error_rows, outcome_scores, with_release_motion,
)
from preprocess import CLUSTERING_RESULTS, DOMAIN, KEY, LABEL, META, PLACEMENT_FEATURES, read_test


def check_distances():
    values = np.array([[1.], [7.]])
    partition = {"centers": np.array([[2.], [8.]])}
    distances = cluster_distances(values, partition)
    assert np.allclose(distances, [[1., 7.], [5., 1.]])
    assert np.array_equal(distances.argmin(axis=1), [0, 1])


def main():
    check_distances()
    with FINAL_CLUSTERS.open("rb") as source:
        model = pickle.load(source)
    test = with_release_motion(read_test(model["development_ids"]))
    method = model.get("method", "ward")
    report_features = model.get("report_features", PLACEMENT_FEATURES)
    values = cluster_values(model, test)
    distances = cluster_distances(values, model["partition"])
    labels = distances.argmin(axis=1)
    opening = measure_opening_times(test)
    rows = test[META + report_features].assign(
        method=method, cluster=labels, distance=distances.min(axis=1), **{OPENING_TIME: opening}
    )
    profiles = pd.DataFrame(model["profiles"]).set_index("cluster")
    for column in ("representative_key", "representative_id", "representative_domain"):
        rows[column] = rows["cluster"].map(profiles[column])
    rows["max_development_distance"] = rows["cluster"].map(model["max_distance"])
    rows["beyond_observed_distance"] = rows["distance"] > rows["max_development_distance"]
    assert rows[KEY].equals(test[KEY]) and rows["representative_key"].notna().all()
    errors = opening_error_rows(opening, labels, profiles["median_annotated_opening_seconds"],
                                model["overall_opening_seconds"])
    opening_mae, baseline_mae = errors.mean(axis=0)
    source_accuracy = outcome_scores(test, labels, model["success_cluster"]) if "success_cluster" in model else {}
    test_metrics = pd.DataFrame([{
        "method": method, "test_n": len(test), "test_clusters_used": len(np.unique(labels)),
        "test_silhouette": silhouette_score(values, labels) if 1 < len(np.unique(labels)) < len(test) else np.nan,
        "test_source_ari": adjusted_rand_score(test[DOMAIN], labels),
        "test_outcome_ari": adjusted_rand_score(test[LABEL], labels),
        "test_both_sources_use_both_clusters": both_sources_use_both_clusters(test, labels),
        "test_macro_outcome_balanced_accuracy": np.mean(list(source_accuracy.values())) if source_accuracy else np.nan,
        **{f"test_{domain}_outcome_balanced_accuracy": score for domain, score in source_accuracy.items()},
        "real_test_annotated": opening.notna().sum(), "real_test_opening_mae_seconds": opening_mae,
        "real_test_baseline_mae_seconds": baseline_mae,
    }])

    counts = []
    for domain, episodes in [("all", rows), *rows.groupby(DOMAIN)]:
        for group, profile in profiles.iterrows():
            assigned = episodes.loc[episodes["cluster"] == group]
            outcomes = assigned[LABEL].value_counts()
            counts.append({"method": method, "domain": domain, "cluster": group,
                           "test_count": len(assigned), "success": outcomes.get("success", 0),
                           "fail": outcomes.get("fail", 0), "representative_key": profile["representative_key"],
                           "mean_distance": assigned["distance"].mean(),
                           "beyond_observed_count": assigned["beyond_observed_distance"].sum(),
                           **{f"median_{name}": assigned[name].dropna().median()
                              for name in [*report_features, OPENING_TIME]}})
    rows.to_csv(CLUSTERING_RESULTS / "clustering_test.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(counts)
    summary.to_csv(CLUSTERING_RESULTS / "clustering_test_counts.csv", index=False, encoding="utf-8-sig")
    test_metrics.to_csv(CLUSTERING_RESULTS / "clustering_test_metrics.csv", index=False)
    print(summary.to_string(index=False))
    print(test_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
