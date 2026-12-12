from pyspark.ml.feature import VectorAssembler, RobustScaler
from pyspark.ml.clustering import GaussianMixture, KMeans
from pyspark.ml import Pipeline


def get_kmeans_pipeline(feature_cols):

    assember = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    scaler = RobustScaler(inputCol="raw_features", outputCol="scaled_features")
    kmeans = KMeans(k=2, seed=42, featuresCol="scaled_features", predictionCol="prediction", initMode="random")
    kmeans_pipeline = Pipeline(stages=[assember, scaler, kmeans])

    return kmeans_pipeline
