import time

from pyspark.ml.feature import VectorAssembler
from xgboost.spark import SparkXGBClassifier


def run_xgboost(spark, datasets, config):

    settings = config["xgboost"]

    features = config["feature_columns"]
    label = config["label_column"]

    start = time.perf_counter()

    train = VectorAssembler(
        inputCols=features,
        outputCol="features"
    ).transform(datasets["train"])

    test = VectorAssembler(
        inputCols=features,
        outputCol="features"
    ).transform(datasets["test"])

    # Distributed XGBoost training
    classifier = SparkXGBClassifier(
        features_col="features",
        label_col=label,
        prediction_col="prediction",
        probability_col="probability",

        num_workers=settings["num_workers"],

        max_depth=settings["max_depth"],
        n_estimators=settings["n_estimators"],
        learning_rate=settings["learning_rate"],

        subsample=settings["subsample"],
        colsample_bytree=settings["colsample_bytree"],

        eval_metric="logloss",
        objective="binary:logistic",
        device="cpu"
    )

    model = classifier.fit(train)

    # Distributed prediction
    predictions = model.transform(test)

    # Materialize prediction computation before timing ends
    predictions.select("prediction").count()

    elapsed = time.perf_counter() - start

    return {
        "model": "Spark XGBoost",
        "training_seconds": elapsed,
        "predictions": predictions,
        "trained_model": model
    }
