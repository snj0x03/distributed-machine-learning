from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("Conf").getOrCreate()

conf = spark.sparkContext.getConf()

keys = [
    "spark.driver.memory",
    "spark.driver.cores",
    "spark.executor.memory",
    "spark.executor.cores",
    "spark.executor.instances",
    "spark.dynamicAllocation.enabled",
    "spark.driver.memoryOverhead",
    "spark.executor.memoryOverhead"
]

for key in keys:
    print(f"{key}: {conf.get(key, 'Not explicitly configured')}")

spark.stop()
