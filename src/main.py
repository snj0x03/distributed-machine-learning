
import json
import os
import time

from pyspark.sql import SparkSession

from config import CONFIG
from common.preprocessing import prepare_dataset
from common.metrics import evaluate_predictions

from tabr.pipeline import run_tabr
from xgboost_pipeline.pipeline import run_xgboost

from utils.helper import save_results


def create_spark():

    return (
        SparkSession.builder
        .appName("TabR-vs-Spark-XGBoost-Benchmark")
        .getOrCreate()
    )


def save_results(results, output_path):

    os.makedirs("results", exist_ok=True)

    with open("results/comparison.json", "w") as f:
        json.dump(results, f, indent=4)

    rows = [
        (
            r["model"],
            r["training_seconds"],
            r["accuracy"],
            r["precision"],
            r["recall"],
            r["f1"],
            r["roc_auc"],
            r["throughput_records_per_second"]
        )
        for r in results
    ]

    columns = [
        "model",
        "training_seconds",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "throughput_records_per_second"
    ]

    spark = SparkSession.getActiveSession()

    spark.createDataFrame(
        rows, columns
    ).write.mode("overwrite").option(
        "header", True
    ).csv(output_path + "comparison_csv/")

    print("\nBENCHMARK RESULTS")

    for result in results:
        print("\n", result["model"])
        for key, value in result.items():
            print(f"{key}: {value}")


def main():

    spark = create_spark()

    print("Preparing shared dataset...")

    datasets = prepare_dataset(spark, CONFIG)

    results = []

    # -------------------------
    # PIPELINE A: TABR
    # -------------------------

    if CONFIG["benchmark"]["run_tabr"]:

        print("\nRunning TabR pipeline...")

        tabr_result = run_tabr(
            spark,
            datasets,
            CONFIG
        )

        metrics = evaluate_predictions(
            tabr_result["predictions"],
            CONFIG["label_column"]
        )

        results.append({
            "model": "TabR",
            "training_seconds": tabr_result["training_seconds"],
            **metrics
        })

    # -------------------------
    # PIPELINE B: XGBOOST
    # -------------------------

    if CONFIG["benchmark"]["run_xgboost"]:

        print("\nRunning Spark XGBoost pipeline...")

        xgb_result = run_xgboost(
            spark,
            datasets,
            CONFIG
        )

        metrics = evaluate_predictions(
            xgb_result["predictions"],
            CONFIG["label_column"]
        )

        results.append({
            "model": "Spark XGBoost",
            "training_seconds": xgb_result["training_seconds"],
            **metrics
        })

    # -------------------------
    # SAVE BENCHMARK
    # -------------------------

    save_results(
        results,
        CONFIG["output_path"]
    )

    for dataset in datasets.values():
        dataset.unpersist()

    spark.stop()


if __name__ == "__main__":
    main()

