# Pune AirPulse

**Next-hour PM2.5 forecasting and early-warning system for Kothrud, Pune, India.**

Pune AirPulse is an end-to-end machine learning project that explores hourly air-quality observations, evaluates forecasting strategies, and provides a REST API for next-hour PM2.5 forecasts.

**Technology:** Python · Pandas · NumPy · Scikit-learn · FastAPI · Pytest · Docker · Render

| Resource          | Link                                                             |
| ----------------- | ---------------------------------------------------------------- |
| Live API          | https://pune-airpulse-api.onrender.com                           |
| API documentation | https://pune-airpulse-api.onrender.com/docs                      |
| Dataset           | [Mendeley Data](https://data.mendeley.com/datasets/9rzgv6xd57/1) |

## Architecture

```mermaid
flowchart TD
    A["Mendeley Dataset<br/>Hourly Pune Air Quality Data"]
    B["Data Preparation<br/>check_forecasting_feasibility.py"]
    C[("Processed Observations<br/>observations.csv")]
    D["Feature Engineering<br/>features.py"]
    E["Model Training & Evaluation<br/>train.py / training.py"]
    F["Strategy Selection<br/>Validation MAE"]
    G["Selected Strategy<br/>Persistence"]

    H["FastAPI Application<br/>api.py"]
    I["Docker Container"]
    J["Render Cloud Deployment"]
    K["POST /predict<br/>current_pm25"]
    L["Next-hour PM2.5 Forecast"]

    A --> B --> C --> D --> E --> F --> G

    G -. "Deployment strategy" .-> H
    H --> I --> J
    K --> H
    H --> L

    style G fill:#d9ead3,stroke:#38761d
    style L fill:#d9ead3,stroke:#38761d
```

## 1. Dataset

Hourly air-quality observations collected at MIT-WPU, Kothrud, Pune.

| Property                   | Description           |
| -------------------------- | --------------------- |
| Period                     | June 2019 – June 2022 |
| Frequency                  | Hourly                |
| Target                     | PM2.5 (µg/m³)         |
| Source observations        | 26,891                |
| Valid next-hour targets    | 26,221                |
| Complete-case observations | 25,139                |

The counts represent timestamped source observations, observations with an available exact next-hour PM2.5 target, and complete modelling observations, respectively.

The original dataset is excluded from Git and must be downloaded separately. Missing PM2.5 values are not interpolated or forward-filled during feature engineering.

## 2. Methodology and Results

The forecasting pipeline uses 18 features, including current PM2.5, time-based features, historical lags, and rolling statistics.

The target is PM2.5 at the exact next-hour timestamp. Chronological training, validation, and test splits preserve time order and prevent temporal leakage.

Four strategies were evaluated: Persistence, Linear Regression, Ridge Regression, and Random Forest.

**Selected strategy: Persistence**

Persistence forecasts the next-hour concentration using the current observation:

`Forecast(t+1) = PM2.5(t)`

It achieved the lowest validation MAE. The test set was reserved for final evaluation.

| Metric | Validation |    Test |
| ------ | ---------: | ------: |
| MAE    |     6.2575 |  6.5476 |
| RMSE   |     9.6607 | 10.6457 |
| R²     |     0.8944 |  0.8940 |

**Deployment note:** The API currently uses Persistence. Forecasts are based on a supplied current PM2.5 value; the service does not retrieve live sensor measurements.

## 3. Reproduce the Project

**Requirements:** Python 3.10, Git, and `unzip`.

### Setup

```bash
git clone https://github.com/PranayIngole7/pune-airpulse-ml.git
cd pune-airpulse-ml

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Data preparation

Create the data directories:

```bash
mkdir -p data/raw data/processed
```

Download the [original dataset](https://data.mendeley.com/datasets/9rzgv6xd57/1) and save the ZIP archive as:

`data/raw/pune_air_pollutants.zip`

Extract and prepare the data:

```bash
unzip -o data/raw/pune_air_pollutants.zip -d data/raw
python scripts/check_forecasting_feasibility.py
```

The preparation script generates `data/processed/observations.csv`.

### Training and evaluation

```bash
python scripts/train.py
```

This runs feature engineering, chronological dataset preparation, model evaluation, strategy selection, and artifact generation. Generated artifacts are stored under `models/`.

The expected selected strategy is **Persistence**. Minor numerical differences may occur across software environments.

## 4. Run the API

Start the application locally:

```bash
PYTHONPATH=src uvicorn pune_airpulse.api:app --reload
```

The API runs at `http://localhost:8000`.

| Method | Endpoint   | Description         |
| ------ | ---------- | ------------------- |
| GET    | `/`        | Project information |
| GET    | `/health`  | Health status       |
| POST   | `/predict` | Next-hour forecast  |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"current_pm25": 38.7}'
```

Interactive documentation: `http://localhost:8000/docs`

## 5. Docker

Build and run:

```bash
docker build -t pune-airpulse:1.0.0 .

docker run -d \
  --name pune-airpulse-api \
  -p 8000:8000 \
  pune-airpulse:1.0.0
```

Check application health:

```bash
curl http://localhost:8000/health
```

Stop the container:

```bash
docker stop pune-airpulse-api
docker rm pune-airpulse-api
```

The Dockerfile supports dynamic port configuration for cloud deployment.

## 6. Testing

Run the automated tests:

```bash
python -m pytest -v
```

Tests cover API behavior, input validation, target and lag alignment, rolling-window leakage prevention, missing-hour handling, and prediction logic.

**Verification:** 15 tests passed. The Docker image built successfully, and the container health endpoint returned HTTP 200.

## 7. Project Structure

```text
pune-airpulse-ml/
├── data/          # Raw and processed datasets
├── models/        # Model metadata and artifacts
├── notebooks/     # Exploration and experiments
├── reports/       # Analysis outputs
├── scripts/       # Data preparation and training
├── src/           # API and forecasting pipeline
├── tests/         # Automated tests
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```