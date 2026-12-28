# Pune AirPulse

Machine learning-based next-hour PM2.5 forecasting and early-warning system focused on Kothrud, Pune, India.

## Project Objective

Pune AirPulse aims to forecast hourly PM2.5 concentrations one hour ahead using historical air pollution observations and time-based features.

## Dataset

- **Location:** MIT-WPU, Kothrud, Pune
- **Period:** June 2019 – June 2022
- **Frequency:** Hourly
- **Target:** PM2.5 (µg/m³)
- **Source:** [Mendeley Data – Air Pollutants Dataset of Pune City, India](https://data.mendeley.com/datasets/9rzgv6xd57/1)

Download the dataset separately and place the original Excel file in the appropriate `data/raw/` directory.

## Project Structure

- `data/` – Raw, external and processed datasets
- `notebooks/` – Exploratory data analysis
- `scripts/` – Dataset inspection and quality assessment
- `src/` – Application and model development
- `models/` – Trained model artifacts
- `reports/` – Analysis reports and figures
- `tests/` – Automated tests

## Development Status

Currently in the exploratory data analysis and data quality assessment stage.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## License
Project licensing and dataset attribution requirements will be documented before release.
