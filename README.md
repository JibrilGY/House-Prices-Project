# 🏠 House Prices — Real-Time House Price Classification

A streaming data analytics application that classifies houses into low-price and high-price categories using Apache Kafka, Apache Spark, and Logistic Regression.

The model is trained with Spark MLlib. Records sent through Kafka are processed by Spark Structured Streaming, and predictions are displayed on a live Streamlit dashboard.

> This project predicts a price category and the probability of belonging to the high-price category. It does not predict the numerical sale price.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Application development |
| Apache Kafka | Streaming records as messages |
| Spark Structured Streaming | Stream processing |
| Spark MLlib | Data preprocessing and model training |
| Logistic Regression | Binary price classification |
| Apache Parquet | Prediction storage |
| Streamlit | Live dashboard |
| Docker Compose | Running Kafka services |

No database is required. Predictions are stored locally as Parquet files.

## System Architecture

```text
                         House Prices — train.csv
                                     |
                         Train / Test / Stream Split
                                     |
                +--------------------+--------------------+
                |                    |                    |
           Training Data         Test Data           Stream Data
                |                    |                    |
          Spark ML Pipeline      Evaluation          producer.py
                |                                         |
            Saved Model                              Apache Kafka
                |                                         |
                +-------------------> Spark Structured Streaming
                                                          |
                                                     Predictions
                                                          |
                                                      Parquet
                                                          |
                                                     Streamlit
```

The Kafka cluster consists of three brokers. The `house-prices` topic is created with three partitions and a replication factor of two.

## Dataset

Source: [House Prices — Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

Only the competition's `train.csv` file is required.

The dataset is split using a fixed random seed (`seed=42`):

- **60%:** Model training
- **20%:** Model evaluation
- **20%:** Streaming simulation

These percentages are approximate because the application uses Spark's `randomSplit`. Actual record counts are saved after training.

The competition's separate `test.csv` file is not used.

### Target Variable

The classification threshold is calculated exclusively from the median `SalePrice` of the training split:

- **0 — Low price:** Sale price below the training median.
- **1 — High price:** Sale price equal to or above the training median.

Neither `SalePrice` nor `Id` is used as a model feature. Actual sale prices are excluded from Kafka messages.

### Selected Features

**Numerical features:**

`LotArea`, `LotFrontage`, `OverallQual`, `OverallCond`, `YearBuilt`, `GrLivArea`, `TotalBsmtSF`, `GarageCars`, `FullBath`, `TotRmsAbvGrd`

**Categorical features:**

`Neighborhood`, `HouseStyle`, `ExterQual`, `KitchenQual`

## Machine Learning Pipeline

Preprocessing and classification are implemented in a single Spark ML pipeline:

1. Replace missing categorical values with `Unknown`.
2. Impute missing numerical values using medians learned from the training data.
3. Encode categorical features with StringIndexer.
4. Apply OneHotEncoder.
5. Combine features with VectorAssembler.
6. Scale features with StandardScaler.
7. Train a Logistic Regression classifier.

The saved pipeline is reused during streaming inference, ensuring consistent preprocessing between training and prediction.

## Project Structure

```text
house_prices_project/
├── config.py             # Shared settings and Spark session configuration
├── train_model.py        # Model training and evaluation
├── producer.py           # Kafka event producer
├── streaming.py          # Stream processing and inference
├── frontend.py           # Streamlit dashboard
├── requirements.txt      # Python dependencies
├── docker-compose.yml    # Kafka services
├── data/
│   ├── train.csv         # Dataset provided by the user
│   └── stream.csv        # Generated during training
├── artifacts/
│   ├── model/            # Saved Spark ML pipeline
│   └── metrics.json      # Evaluation results and model information
└── out/
    ├── predictions/      # Parquet outputs grouped by batch
    └── checkpoint/       # Spark Streaming checkpoint data
```

## Requirements

- Python 3.11 or 3.12
- Java JDK 17
- Docker
- Docker Compose v2
- Internet access during initial setup to download dependencies and Docker images

The commands below are intended for Linux. Python applications run locally, while Kafka services run in Docker.

## Installation

### 1. Set Up the Python Environment

Run the following commands from the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade -r requirements.txt
```

Check the Java version:

```bash
java -version
```

Use JDK 17. If `JAVA_HOME` is configured, it must point to the correct JDK directory.

### 2. Add the Dataset

Download `train.csv` from Kaggle and place it at:

```text
data/train.csv
```

### 3. Start Kafka

```bash
docker compose up -d --wait
docker compose ps
```

Verify that all three Kafka services are healthy.

### 4. Create the Kafka Topic

```bash
docker compose exec kafka-1 /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server kafka-1:9092 \
  --create \
  --if-not-exists \
  --topic house-prices \
  --partitions 3 \
  --replication-factor 2
```

Inspect the topic configuration:

```bash
docker compose exec kafka-1 /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server kafka-1:9092 \
  --describe \
  --topic house-prices
```

### 5. Train the Model

```bash
python train_model.py
```

This generates:

- The saved Spark ML pipeline
- Evaluation results in `artifacts/metrics.json`
- Streaming records in `data/stream.csv`

Training normally needs to run only once. If the model directory already exists, the script stops to prevent accidental replacement.

## Running the Application

Open three terminals in the project directory. Activate the virtual environment in each terminal.

### Terminal 1 — Spark Streaming

```bash
source .venv/bin/activate
python streaming.py
```

Spark downloads its Kafka connector dependencies on the first run.

### Terminal 2 — Streamlit Dashboard

```bash
source .venv/bin/activate
streamlit run frontend.py
```

Dashboard: http://localhost:8501

### Terminal 3 — Kafka Producer

```bash
source .venv/bin/activate
python producer.py
```

The producer sends approximately one record per second and exits after sending all streaming records.

While the streaming application is running, the Spark UI is available by default at:

http://localhost:4040

## Dashboard Features

The dashboard displays:

- The price threshold calculated from the training data
- Held-out test Accuracy, weighted F1, and ROC AUC
- Record counts for the training, test, and streaming splits
- Total processed events
- Events classified as high-price
- Events from the last 60 seconds
- Event counts grouped into 10-second intervals
- A prediction table containing the latest 100 records

The live panel refreshes every five seconds while the browser session is active. Processing the first Spark batch may take longer.

> The current dashboard interface uses Turkish labels.

## Model Evaluation

The model is evaluated on a held-out test split that is not used during training.

Reported results include:

- Accuracy
- Weighted F1
- ROC AUC
- Record counts grouped by actual and predicted class

Actual evaluation results are written to `artifacts/metrics.json` after training. Performance values are not hard-coded.

## Operational Notes

- The application simulates a live stream by sending a static dataset one record at a time.
- Spark uses a five-second micro-batch trigger interval. Actual processing time depends on available resources.
- The dashboard reads only completed Parquet batch directories.
- Checkpoint data preserves Spark's progress through Kafka records.
- Do not delete `out/checkpoint` and `out/predictions` independently.
- Restarting the producer sends the same houses again as new events. The dashboard counts processed events, not unique houses.
- The dashboard is designed for a small educational dataset and combines completed results in memory.

## Stopping the Application

Press `Ctrl+C` in each terminal running a Python application.

Stop the Kafka services:

```bash
docker compose stop
```

## Troubleshooting

Inspect Kafka logs:

```bash
docker compose logs --tail=100
```

Check the installed PySpark version and verify that its ML module imports successfully:

```bash
python -c "import pyspark; from pyspark.ml import Pipeline; print(pyspark.__version__)"
```

The expected PySpark version is `3.5.6`.

Install dependencies from `requirements.txt` and ensure that PyCharm uses the project's `.venv` interpreter.
