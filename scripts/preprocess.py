import argparse
import os

from pyspark.sql import SparkSession, functions as F
from pyspark.storagelevel import StorageLevel


DATASETS = {
    "HIGGS": 28,
    "SUSY": 18
}

TRAIN_RATIO = 0.8
SEED = 42


def preprocess_dataset(spark, input_path, output_path):

    # Detect dataset from filename
    name = os.path.basename(input_path).split(".")[0].upper()

    if name not in DATASETS:
        raise ValueError(f"Unsupported dataset: {name}")

    n_features = DATASETS[name]
    n_columns = n_features + 1

    print(f"Processing {name}...")

    # Read CSV
    raw_df = spark.read.csv(
        input_path,
        header=False,
        inferSchema=False
    )

    if len(raw_df.columns) != n_columns:
        raise ValueError(
            f"{name}: expected {n_columns} columns, "
            f"got {len(raw_df.columns)}"
        )

    # Rename columns
    columns = ["label"] + [
        f"feature_{i}" for i in range(n_features)
    ]

    df = raw_df.toDF(*columns)

    # Cast to double
    for col in columns:
        df = df.withColumn(col, F.col(col).cast("double"))

    # Remove null, NaN and infinite values
    valid_condition = None

    for col in columns:
        condition = (
            F.col(col).isNotNull()
            & (~F.isnan(F.col(col)))
            & (F.abs(F.col(col)) != float("inf"))
        )

        valid_condition = (
            condition if valid_condition is None
            else valid_condition & condition
        )

    df = df.filter(valid_condition)
    df = df.persist(StorageLevel.MEMORY_AND_DISK)

    # Split dataset
    train_df, test_df = df.randomSplit(
        [TRAIN_RATIO, 1.0 - TRAIN_RATIO],
        seed=SEED
    )

    # Save Parquet
    dataset_path = os.path.join(output_path, name)

    train_df.write.mode("overwrite").parquet(
        os.path.join(dataset_path, "train")
    )

    test_df.write.mode("overwrite").parquet(
        os.path.join(dataset_path, "test")
    )

    print(f"\n{name} preprocessing completed")
    print(f"Training rows: {train_df.count()}")
    print(f"Testing rows: {test_df.count()}")
    print(f"Output: {dataset_path}")

    df.unpersist()


def main():

    parser = argparse.ArgumentParser(
        description="Preprocess UCI HIGGS and SUSY datasets"
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
    )

    args = parser.parse_args()

    spark = (
        SparkSession.builder
        .appName("DatasetPreprocessing")
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .getOrCreate()
    )

    try:
        preprocess_dataset(
            spark,
            args.input,
            args.output
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

