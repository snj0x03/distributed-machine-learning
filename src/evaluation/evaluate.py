import numpy as np
import math
import pyspark.sql.functions as F
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.storagelevel import StorageLevel

def _comb2(n: int) -> float:
    return n * (n - 1) / 2.0 if n >= 2 else 0.0


def compute_external_metrics(contingency_rows):
    """Compute label-based clustering metrics from (label, prediction, count) rows."""
    labels = sorted({int(r["label"]) for r in contingency_rows})
    preds = sorted({int(r["prediction"]) for r in contingency_rows})

    label_to_idx = {v: i for i, v in enumerate(labels)}
    pred_to_idx = {v: j for j, v in enumerate(preds)}

    mat = np.zeros((len(labels), len(preds)), dtype=np.int64)
    for r in contingency_rows:
        mat[label_to_idx[int(r["label"])], pred_to_idx[int(r["prediction"])]] += int(r["count"])

    n_total = int(mat.sum())
    if n_total == 0:
        return {}

    row_sums = mat.sum(axis=1)
    col_sums = mat.sum(axis=0)

    # Purity
    purity = float(mat.max(axis=0).sum() / n_total)

    # Adjusted Rand Index & Fowlkes-Mallows Index
    sum_comb_ij = sum(_comb2(int(v)) for v in mat.ravel())
    sum_comb_a = sum(_comb2(int(v)) for v in row_sums)
    sum_comb_b = sum(_comb2(int(v)) for v in col_sums)
    total_comb = _comb2(n_total)

    expected_index = (sum_comb_a * sum_comb_b) / total_comb if total_comb > 0 else 0.0
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected_index
    if denom == 0:
        ari = 1.0 if sum_comb_ij == expected_index else 0.0
    else:
        ari = (sum_comb_ij - expected_index) / denom

    fm_denom = math.sqrt(sum_comb_a * sum_comb_b)
    fowlkes_mallows = (sum_comb_ij / fm_denom) if fm_denom > 0 else 0.0

    # Entropy & Mutual Information (natural log, matching scikit-learn)
    p_rows = row_sums[row_sums > 0] / n_total
    p_cols = col_sums[col_sums > 0] / n_total
    h_true = float(-np.sum(p_rows * np.log(p_rows)))
    h_pred = float(-np.sum(p_cols * np.log(p_cols)))

    mi = 0.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            c_ij = mat[i, j]
            if c_ij > 0:
                mi += (c_ij / n_total) * math.log((n_total * c_ij) / (row_sums[i] * col_sums[j]))

    homogeneity = 1.0 if h_true == 0 else mi / h_true
    completeness = 1.0 if h_pred == 0 else mi / h_pred
    if homogeneity + completeness == 0:
        v_measure = 0.0
    else:
        v_measure = 2.0 * homogeneity * completeness / (homogeneity + completeness)

    nmi = 1.0 if (h_true + h_pred) == 0 else (2.0 * mi) / (h_true + h_pred)

    # Best-aligned binary classification metrics for k=2 (labels 0 and 1)
    aligned_acc = aligned_prec = aligned_rec = aligned_f1 = float("nan")
    if set(labels).issubset({0, 1}) and set(preds).issubset({0, 1}):
        # Build full 2x2 matrix indexed by [true_label, pred_cluster]
        m2 = np.zeros((2, 2), dtype=np.int64)
        for r in contingency_rows:
            m2[int(r["label"]), int(r["prediction"])] += int(r["count"])

        direct_correct = int(m2[0, 0] + m2[1, 1])
        flipped_correct = int(m2[0, 1] + m2[1, 0])

        if direct_correct >= flipped_correct:
            tn, fp, fn, tp = int(m2[0, 0]), int(m2[0, 1]), int(m2[1, 0]), int(m2[1, 1])
        else:
            tn, fp, fn, tp = int(m2[0, 1]), int(m2[0, 0]), int(m2[1, 1]), int(m2[1, 0])

        aligned_acc = (tp + tn) / n_total
        aligned_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        aligned_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        aligned_f1 = (
            2.0 * aligned_prec * aligned_rec / (aligned_prec + aligned_rec)
            if (aligned_prec + aligned_rec) > 0 else 0.0
        )

    return {
        "purity": float(purity),
        "ari": float(ari),
        "nmi": float(nmi),
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "fowlkes_mallows": float(fowlkes_mallows),
        "aligned_accuracy": float(aligned_acc),
        "aligned_precision": float(aligned_prec),
        "aligned_recall": float(aligned_rec),
        "aligned_f1": float(aligned_f1),
    }


def compute_internal_scatter_metrics(df_arr, n_features: int):
    """Compute Test WSSSE, Calinski-Harabasz Index, and Davies-Bouldin Index in Spark."""
    centroid_exprs = [F.count("*").alias("n_k")] + [
        F.avg(F.col("_arr")[i]).alias(f"_c_{i}") for i in range(n_features)
    ]
    cluster_rows = df_arr.groupBy("prediction").agg(*centroid_exprs).collect()
    k_eff = len(cluster_rows)

    cluster_sizes = {int(r["prediction"]): int(r["n_k"]) for r in cluster_rows}
    if k_eff < 2:
        return {
            "test_wssse": float("nan"),
            "calinski_harabasz": float("nan"),
            "davies_bouldin": float("nan"),
            "cluster_sizes": cluster_sizes,
        }

    centroids = {
        int(r["prediction"]): np.array([float(r[f"_c_{i}"]) for i in range(n_features)], dtype=np.float64)
        for r in cluster_rows
    }
    n_total = sum(cluster_sizes.values())
    global_centroid = sum(cluster_sizes[cid] * centroids[cid] for cid in centroids) / n_total

    def _centroid_col(dim_idx: int):
        expr = F.lit(None).cast("double")
        for cid, vec in centroids.items():
            expr = F.when(F.col("prediction") == cid, F.lit(float(vec[dim_idx]))).otherwise(expr)
        return expr

    sq_dist_expr = sum((F.col("_arr")[i] - _centroid_col(i)) ** 2 for i in range(n_features))
    scatter_rows = (
        df_arr
        .withColumn("_sq_dist", sq_dist_expr)
        .withColumn("_dist", F.sqrt(F.col("_sq_dist")))
        .groupBy("prediction")
        .agg(F.sum("_sq_dist").alias("sse_k"), F.sum("_dist").alias("dist_sum_k"))
        .collect()
    )

    ss_w = sum(float(r["sse_k"]) for r in scatter_rows)
    s_k = {int(r["prediction"]): float(r["dist_sum_k"]) / cluster_sizes[int(r["prediction"])] for r in scatter_rows}
    ss_b = sum(
        cluster_sizes[cid] * float(np.sum((centroids[cid] - global_centroid) ** 2))
        for cid in centroids
    )

    chi = (ss_b / (k_eff - 1)) / (ss_w / (n_total - k_eff)) if ss_w > 0 and n_total > k_eff else float("nan")

    cids = sorted(centroids.keys())
    dbi_terms = []
    for i in cids:
        ratios = []
        for j in cids:
            if i == j:
                continue
            m_ij = float(np.linalg.norm(centroids[i] - centroids[j]))
            ratios.append((s_k[i] + s_k[j]) / m_ij if m_ij > 0 else float("inf"))
        dbi_terms.append(max(ratios))
    dbi = float(np.mean(dbi_terms))

    return {
        "test_wssse": float(ss_w),
        "calinski_harabasz": float(chi),
        "davies_bouldin": float(dbi),
        "cluster_sizes": cluster_sizes,
    }

def evaluate_predictions(predictions, features_col, n_features):

    df_arr = predictions.select(
        F.col("label").cast("int").alias("label"),
        F.col("prediction").cast("int").alias("prediction"),
        vector_to_array(F.col(features_col)).alias("_arr"),
    ).persist(StorageLevel.MEMORY_AND_DISK)

    cont_rows = df_arr.groupBy("label", "prediction").count().collect()

    ext = compute_external_metrics(cont_rows)
    int = compute_internal_scatter_metrics(df_arr, n_features)

    sil_euclid = ClusteringEvaluator(
        featuresCol=features_col,
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    ).evaluate(predictions)

    sil_cosine = ClusteringEvaluator(
        featuresCol=features_col,
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure="cosine",
    ).evaluate(predictions)

    return {
        "silhouette_sq_enclid": sil_euclid,
        "silhouette_cosine": sil_cosine,
        **int,
        **ext,
    }
