import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
ARTIFACTS = BASE / "artifacts"

MODEL = ARTIFACTS / "model"
METRICS = ARTIFACTS / "metrics.json"
STREAM_CSV = DATA / "stream.csv"

RESULTS = BASE / "out" / "predictions"
CHECKPOINT = BASE / "out" / "checkpoint"

TOPIC = "house-prices"
BROKERS = "localhost:19092,localhost:29092,localhost:39092"

NUMERIC = [
    "LotArea",
    "LotFrontage",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "FullBath",
    "TotRmsAbvGrd",
]

CATEGORICAL = [
    "Neighborhood",
    "HouseStyle",
    "ExterQual",
    "KitchenQual",
]


def make_spark(name, kafka=False):
    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable

    builder = (
        SparkSession.builder
        .appName(name)
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "3")
        .config("spark.sql.session.timeZone", "UTC")
    )

    if kafka:
        builder = builder.config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.6",
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark