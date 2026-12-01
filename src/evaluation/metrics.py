import time

from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)


def evaluate_predictions(predictions, label="label"):

    predictions = predictions.cache()

    start = time.perf_counter()
    count = predictions.count()
    inference_materialization = time.perf_counter() - start

    accuracy = MulticlassClassificationEvaluator(
        labelCol=label,
        predictionCol="prediction",
        metricName="accuracy"
    ).evaluate(predictions)

    precision = MulticlassClassificationEvaluator(
        labelCol=label,
        predictionCol="prediction",
        metricName="weightedPrecision"
    ).evaluate(predictions)

    recall = MulticlassClassificationEvaluator(
        labelCol=label,
        predictionCol="prediction",
        metricName="weightedRecall"
    ).evaluate(predictions)

    f1 = MulticlassClassificationEvaluator(
        labelCol=label,
        predictionCol="prediction",
        metricName="f1"
    ).evaluate(predictions)

    auc = BinaryClassificationEvaluator(
        labelCol=label,
        rawPredictionCol="probability",
        metricName="areaUnderROC"
    ).evaluate(predictions)

    return {
        "test_records": count,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "prediction_materialization_seconds": inference_materialization,
        "throughput_records_per_second": (
            count / inference_materialization
            if inference_materialization > 0 else 0
        )
    }
