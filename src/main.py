import json
import os
import time
import argparse

from pyspark.sql import SparkSession
from pyspark.storagelevel import StorageLevel

from dataset.load import prepare_dataset
from evaluation.evaluate import evaluate_predictions
from pipeline.kmeans import get_kmeans_pipeline
from pipeline.kmeansplus import get_kmeansplus_pipeline
from pipeline.gmm import get_gmm_pipeline 


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("-i", "--input")
    parser.add_argument("-o", "--output")
    parser.add_argument("-n", "--name")
    parser.add_argument("-x", "--node")

    args = parser.parse_args()
    
    spark = (
        SparkSession.builder
        .appName("Final")
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "16")   
        .getOrCreate()
    )

    results = []


    # Preprocessing
    
    processing_start = time.perf_counter()
    train_df, test_df, features_col, n_features = prepare_dataset(spark, args.input, args.name)
    train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
    test_df = test_df.persist(StorageLevel.MEMORY_AND_DISK)
    processing_end = time.perf_counter()

    results.append({
        "dataset_loading_time": processing_end - processing_start,
    })


    # K-means 

    print("K-means Pipeline")

    kmeans_pipeline = get_kmeans_pipeline(features_col)

    fit_start = time.perf_counter()
    kmeans_model = kmeans_pipeline.fit(train_df)
    fit_end = time.perf_counter()

    predict_start = time.perf_counter()
    kmeans_predictions = kmeans_model.transform(test_df)
    predict_end = time.perf_counter()

    evaluate_start = time.perf_counter()
    kmeans_score = evaluate_predictions(kmeans_predictions, "scaled_features", n_features)
    evaluate_end = time.perf_counter()

    results.append({
        "model": "K-means",
        "training_time": fit_end - fit_start,
        "prediction_time": predict_end - predict_start,
        "evluation_time": evaluate_end - evaluate_start,
        **kmeans_score
    })


    # K-means++

    print("K-means++ Pipeline")

    kmeansplus_pipeline = get_kmeansplus_pipeline(features_col)

    fit_start = time.perf_counter()
    kmeansplus_model = kmeansplus_pipeline.fit(train_df)
    fit_end = time.perf_counter()

    predict_start = time.perf_counter()
    kmeansplus_predictions = kmeansplus_model.transform(test_df)
    predict_end = time.perf_counter()

    evaluate_start = time.perf_counter()
    kmeansplus_score = evaluate_predictions(kmeansplus_predictions, "scaled_features", n_features)
    evaluate_end = time.perf_counter()

    results.append({
        "model": "K-means++",
        "training_time": fit_end - fit_start,
        "prediction_time": predict_end - predict_start,
        "evluation_time": evaluate_end - evaluate_start,
        **kmeansplus_score
    })


    # GMM

    print("GMM Pipeline")
    
    gmm_pipeline = get_gmm_pipeline(features_col)

    fit_start = time.perf_counter()
    gmm_model = gmm_pipeline.fit(train_df)
    fit_end = time.perf_counter()

    predict_start = time.perf_counter()
    gmm_predictions = gmm_model.transform(test_df)
    predict_end = time.perf_counter()

    evaluate_start = time.perf_counter()
    gmm_score = evaluate_predictions(gmm_predictions, "scaled_features", n_features)
    evaluate_end = time.perf_counter()

    results.append({
        "model": "GMM",
        "training_time": fit_end - fit_start,
        "prediction_time": predict_end - predict_start,
        "evluation_time": evaluate_end - evaluate_start,
        **gmm_score
    })


    # Save Benchmark

    results_df = spark.createDataFrame(results)
    results_df.write.mode("overwrite").json(f"{args.output}/{args.name}_{args.node}")

    spark.stop()


if __name__ == "__main__":
    main()

