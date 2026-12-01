import time
from pyspark.ml.torch.distributor import TorchDistributor
from pipeline.tabr.train import train


def run_tabr(spark, datasets, config):

    settings = config["tabr"]

    # Stage datasets for Petastorm.
    # Use an HDFS-compatible shared path accessible
    # by every EMR executor.
    base = "hdfs:///tmp/tabr-benchmark"

    for name in ["train", "validation", "test"]:

        datasets[name].write.mode("overwrite").parquet(
            f"{base}/{name}"
        )

    start = time.perf_counter()

    distributor = TorchDistributor(
        num_processes=settings["num_processes"],
        local_mode=False,
        use_gpu=False
    )

    # distributor.run(
    #     "tabr/train.py",
    #     "--train-path", f"{base}/train",
    #     "--validation-path", f"{base}/validation",
    #     "--test-path", f"{base}/test",
    #     "--epochs", str(settings["epochs"]),
    #     "--batch-size", str(settings["batch_size"]),
    #     "--hidden-dim", str(settings["hidden_dim"]),
    #     "--top-k", str(settings["top_k"]),
    #     "--learning-rate", str(settings["learning_rate"]),
    #     "--output-path", config["output_path"] + "tabr/"
    # )

    distributor.run(train, epochs=10, num_classes=10)

    elapsed = time.perf_counter() - start

    # Training worker writes test predictions to this location.
    predictions = spark.read.parquet(
        config["output_path"] + "tabr/test_predictions/"
    )

    return {
        "model": "TabR",
        "training_seconds": elapsed,
        "predictions": predictions
    }
