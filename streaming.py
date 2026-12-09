from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from config import (
    BROKERS,
    CATEGORICAL,
    CHECKPOINT,
    MODEL,
    NUMERIC,
    RESULTS,
    TOPIC,
    make_spark,
)


def main():
    if not MODEL.exists():
        raise FileNotFoundError(
            "Önce train_model.py çalıştırılmalı."
        )

    spark = make_spark("HousePrices-Streaming", kafka=True)

    try:
        model = PipelineModel.load(str(MODEL))

        schema = StructType([
            StructField("Id", LongType()),
            StructField("event_id", StringType()),
            StructField("event_time", StringType()),
            *[
                StructField(c, DoubleType())
                for c in NUMERIC
            ],
            *[
                StructField(c, StringType())
                for c in CATEGORICAL
            ],
        ])

        source = (
            spark.readStream
            .format("kafka")
            .option("kafka.bootstrap.servers", BROKERS)
            .option("subscribe", TOPIC)
            .option("startingOffsets", "earliest")
            .option("maxOffsetsPerTrigger", 100)
            .load()
        )

        events = (
            source.select(
                F.from_json(
                    F.col("value").cast("string"),
                    schema,
                ).alias("event")
            )
            .select("event.*")
            .withColumn(
                "event_time",
                F.to_timestamp("event_time"),
            )
        )

        events = events.filter(
            F.col("Id").isNotNull()
            & F.col("event_id").isNotNull()
            & F.col("event_time").isNotNull()
        )

        def process_batch(batch, batch_id):
            destination = RESULTS / f"batch_{batch_id:08d}"

            # Spark aynı batch'i yeniden denerse,
            # tamamlanmış çıktıyı tekrar yazma.
            if (
                (destination / "_SUCCESS").exists()
                or batch.isEmpty()
            ):
                return

            result = (
                model.transform(batch)
                .select(
                    "event_id",
                    "event_time",
                    "Id",
                    "Neighborhood",
                    "GrLivArea",
                    "OverallQual",
                    F.col("prediction").cast("int").alias(
                        "prediction"
                    ),
                    vector_to_array("probability")[1].alias(
                        "high_price_probability"
                    ),
                    F.lit(batch_id).alias("batch_id"),
                )
                .cache()
            )

            try:
                (
                    result.coalesce(1)
                    .write
                    .mode("overwrite")
                    .parquet(str(destination))
                )

                print(f"Tamamlanan micro-batch: {batch_id}")
                result.show(5, truncate=False)

            finally:
                result.unpersist()

        query = (
            events.writeStream
            .foreachBatch(process_batch)
            .option(
                "checkpointLocation",
                str(CHECKPOINT),
            )
            .trigger(processingTime="5 seconds")
            .start()
        )

        print("Akış başladı. Spark UI: http://localhost:4040")
        query.awaitTermination()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()