import json

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    SQLTransformer,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import functions as F

from config import (
    ARTIFACTS,
    CATEGORICAL,
    DATA,
    METRICS,
    MODEL,
    NUMERIC,
    STREAM_CSV,
    make_spark,
)


def main():
    if not (DATA / "train.csv").exists():
        raise FileNotFoundError(
            "Kaggle train.csv dosyasını data klasörüne koy."
        )

    if MODEL.exists():
        raise RuntimeError(
            "Model zaten var. Normal çalıştırmada yeniden eğitme."
        )

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    spark = make_spark("HousePrices-Training")

    try:
        raw = (
            spark.read
            .option("header", True)
            .option("nullValue", "NA")
            .csv(str(DATA / "train.csv"))
        )

        df = (
            raw.select(
                F.col("Id").cast("long").alias("Id"),
                *[
                    F.col(c).cast("double").alias(c)
                    for c in NUMERIC
                ],
                *[
                    F.col(c).cast("string").alias(c)
                    for c in CATEGORICAL
                ],
                F.col("SalePrice").cast("double").alias("SalePrice"),
            )
            .filter(F.col("SalePrice") > 0)
            .cache()
        )

        train, test, stream = df.randomSplit(
            [0.6, 0.2, 0.2],
            seed=42,
        )

        train = train.cache()
        test = test.cache()
        stream = stream.cache()

        sizes = {
            "train": train.count(),
            "test": test.count(),
            "stream": stream.count(),
        }

        if min(sizes.values()) == 0:
            raise ValueError("Eğitim, test veya akış bölümü boş.")

        # Veri sızıntısını önlemek için eşik yalnızca
        # eğitim bölümünden hesaplanır.
        threshold = train.approxQuantile(
            "SalePrice", [0.5], 0.0
        )[0]

        train = train.withColumn(
            "label",
            (F.col("SalePrice") >= threshold).cast("double"),
        )

        test = test.withColumn(
            "label",
            (F.col("SalePrice") >= threshold).cast("double"),
        )

        for part in (train, test):
            if part.select("label").distinct().count() != 2:
                raise ValueError(
                    "Eğitim ve test bölümlerinde iki sınıf da bulunmalı."
                )

        clean = [c + "_clean" for c in CATEGORICAL]
        indexed = [c + "_idx" for c in CATEGORICAL]
        encoded = [c + "_ohe" for c in CATEGORICAL]
        imputed = [c + "_imputed" for c in NUMERIC]

        expressions = ", ".join(
            f"COALESCE(`{c}`, 'Unknown') AS `{c}_clean`"
            for c in CATEGORICAL
        )

        pipeline = Pipeline(stages=[
            SQLTransformer(
                statement=f"SELECT *, {expressions} FROM __THIS__"
            ),

            Imputer(
                inputCols=NUMERIC,
                outputCols=imputed,
                strategy="median",
            ),

            StringIndexer(
                inputCols=clean,
                outputCols=indexed,
                handleInvalid="keep",
            ),

            OneHotEncoder(
                inputCols=indexed,
                outputCols=encoded,
                handleInvalid="keep",
                dropLast=False,
            ),

            VectorAssembler(
                inputCols=imputed + encoded,
                outputCol="raw_features",
            ),

            StandardScaler(
                inputCol="raw_features",
                outputCol="features",
                withMean=False,
                withStd=True,
            ),

            LogisticRegression(
                featuresCol="features",
                labelCol="label",
                maxIter=100,
                regParam=0.1,
                standardization=False,
            ),
        ])

        model = pipeline.fit(train)
        predictions = model.transform(test).cache()

        scores = {}

        for metric in ("accuracy", "f1"):
            evaluator = MulticlassClassificationEvaluator(
                labelCol="label",
                predictionCol="prediction",
                metricName=metric,
            )
            scores[metric] = evaluator.evaluate(predictions)

        scores["auc"] = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName="areaUnderROC",
        ).evaluate(predictions)

        confusion = [
            row.asDict()
            for row in (
                predictions
                .groupBy("label", "prediction")
                .count()
                .collect()
            )
        ]

        info = {
            "price_threshold": threshold,
            "split_counts": sizes,
            "metrics": scores,
            "confusion_matrix": confusion,
            "numeric_features": NUMERIC,
            "categorical_features": CATEGORICAL,
            "seed": 42,
        }

        model.write().save(str(MODEL))

        # Akış kayıtları eğitim/test kayıtlarından ayrıdır.
        # Gerçek satış fiyatını Kafka'ya göndermiyoruz.
        (
            stream
            .select("Id", *NUMERIC, *CATEGORICAL)
            .orderBy("Id")
            .toPandas()
            .to_csv(STREAM_CSV, index=False)
        )

        METRICS.write_text(
            json.dumps(info, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(json.dumps(info, indent=2, ensure_ascii=False))
        print("Model ve stream.csv kaydedildi.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()