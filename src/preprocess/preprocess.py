from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.storagelevel import StorageLevel


def prepare_dataset(spark, config):

    df = spark.read.parquet(config["input_path"])

    features = config["feature_columns"]
    label = config["label_column"]

    df = df.select(
        *[F.col(c).cast("double").alias(c) for c in features],
        F.col(label).cast("double").alias(label)
    ).dropna()

    train, validation, test = df.randomSplit(
        [
            config["split"]["train"],
            config["split"]["validation"],
            config["split"]["test"]
        ],
        seed=config["split"]["seed"]
    )

    for dataset in [train, validation, test]:
        dataset.persist(StorageLevel.MEMORY_AND_DISK)
        dataset.count()

    return {
        "train": train,
        "validation": validation,
        "test": test
    }


def assemble_features(dataset, config):

    assembler = VectorAssembler(
        inputCols=config["feature_columns"],
        outputCol="features",
        handleInvalid="error"
    )

    return assembler.transform(dataset)
