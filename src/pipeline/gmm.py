from pyspark.ml.feature import VectorAssembler, RobustScaler
from pyspark.ml.clustering import GaussianMixture
from pyspark.ml import Pipeline


def get_gmm_pipeline(feature_cols):

    assember = VectorAssembler(inputCols=feature_cols, outputCol="raw_features")
    scaler = RobustScaler(inputCol="raw_features", outputCol="scaled_features")
    gmm = GaussianMixture(k=2, tol=0.01, seed=42, featuresCol="scaled_features", predictionCol="prediction", probabilityCol="probability")
    gmm_pipeline = Pipeline(stages=[assember, scaler, gmm])

    return gmm_pipeline
