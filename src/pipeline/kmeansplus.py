from pyspark.ml.feature import VectorAssembler, RobustScaler
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml import Pipeline


def get_kmeansplus_pipeline(feature_cols):

    assember = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    scaler = RobustScaler(inputCol="raw_features", outputCol="scaled_features")
    kmeansplus = KMeans(k=2, seed=42, featuresCol="scaled_features", predictionCol="prediction", initMode="k-means||")
    kmeansplus_pipeline = Pipeline(stages=[assember, scaler, kmeansplus])

    return kmeansplus_pipeline
