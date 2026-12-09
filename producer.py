import json
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
from kafka import KafkaProducer

from config import (
    BROKERS,
    CATEGORICAL,
    NUMERIC,
    STREAM_CSV,
    TOPIC,
)


def main():
    if not STREAM_CSV.exists():
        raise FileNotFoundError(
            "Önce train_model.py çalıştırılmalı."
        )

    data = pd.read_csv(STREAM_CSV)

    producer = KafkaProducer(
        bootstrap_servers=BROKERS.split(","),
        key_serializer=lambda key: key.encode("utf-8"),
        value_serializer=lambda value: json.dumps(
            value, allow_nan=False
        ).encode("utf-8"),
        acks="all",
        enable_idempotence=True,
        retries=10,
        max_in_flight_requests_per_connection=1,
    )

    try:
        for _, row in data.iterrows():
            event = {
                "Id": int(row["Id"]),
                "event_id": str(uuid.uuid4()),
                "event_time": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            for c in NUMERIC:
                event[c] = (
                    None if pd.isna(row[c]) else float(row[c])
                )

            for c in CATEGORICAL:
                event[c] = (
                    None if pd.isna(row[c]) else str(row[c])
                )

            producer.send(
                TOPIC,
                key=str(event["Id"]),
                value=event,
            ).get(timeout=30)

            print(f"Gönderildi: ev {event['Id']}")
            time.sleep(1)

    except KeyboardInterrupt:
        print("Producer durduruldu.")

    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()