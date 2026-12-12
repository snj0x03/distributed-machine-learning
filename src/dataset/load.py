from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.storagelevel import StorageLevel


def prepare_dataset(spark, input_path, name):

    config = {
        "HIGGS": 28,
        "SUSY": 18
    }

    name = name.upper()

    n_features = config[name]
    
    feature_cols = [f"feature_{i}" for i in range(n_features)]

    label_col = "label"

    train_df = spark.read.parquet(f"{input_path}/{name}/train")
    test_df = spark.read.parquet(f"{input_path}/{name}/test")

    return train_df, test_df, feature_cols, n_features

