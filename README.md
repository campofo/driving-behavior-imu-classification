# Driving Behavior IMU Classification

This project classifies aggressive driving maneuvers from IMU sensor data. It includes data loading, feature extraction, classical machine learning models, deep learning models, explainability scripts, simulation/plotting utilities, and a LaTeX research report.

## Project Structure

```text
.
├── config.py                 # Shared paths and experiment settings
├── requirements.txt          # Python dependencies
├── src/
│   ├── loader.py             # Raw and processed feature loading
│   ├── features.py           # Sliding windows and feature extraction
│   ├── train.py              # Random Forest, XGBoost, and SVM training
│   ├── train_dl.py           # CNN and CNN-LSTM training
│   ├── explain.py            # Explainability utilities
│   ├── explain_rf.py         # Random Forest explainability
│   ├── models.py             # Deep learning model definitions
│   └── simulate.py           # Sensor sequence visualization
├── data/
│   ├── raw/                  # Raw sensor CSV data
│   └── processed/            # Pre-extracted feature CSV files
├── results/                  # Metrics and generated outputs
├── docs/                     # Supporting documentation
└── research_report.tex       # Research report source
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Load and inspect the available data:

```bash
python src/loader.py
```

Train and evaluate classical ML models with leave-one-driver-out cross-validation:

```bash
python src/train.py
```

Train and evaluate deep learning models:

```bash
python src/train_dl.py
```

Generate example maneuver plots from raw sensor windows:

```bash
python src/simulate.py
```

## Data

The project expects raw sensor data under `data/raw/` and processed feature files under `data/processed/Features By Window Size/`. Paths and core experiment settings are configured in `config.py`.

## Outputs

Training scripts write metrics to `results/metrics.csv` and save generated figures under `results/figures/`.

## Notes

- Labels map to four maneuver classes: sudden acceleration, sudden right turn, sudden left turn, and sudden brake.
- Some scripts synthesize `driver_id` values when the feature files do not include driver identifiers, so leave-one-driver-out validation can still run.
- Generated caches, virtual environments, figures, model checkpoints, and local editor files are excluded by `.gitignore`.
