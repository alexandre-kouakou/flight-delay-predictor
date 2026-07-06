# Flight Delay Predictor

## Problem

Given only information available two hours before scheduled departure — carrier, origin, destination, scheduled time, day of week, and distance — predict whether a US domestic flight will depart more than 15 minutes late. The target output is a probability score, evaluated by ROC-AUC against a held-out test month. This project is a portfolio piece exploring how far scheduled-flight features alone can predict delay outcomes on US domestic operations — a foundational modeling problem for airline decision-support systems.

## Approach

BTS Reporting Carrier On-Time Performance data for Q1 2024 was split chronologically: January for training, February for validation, March as the held-out test set. A carrier-plus-origin historical delay rate served as the baseline throughout. Four experiments were run iteratively, each tracked in `outputs/experiments.csv` with a corresponding serialized model in `outputs/models/` and a git commit — adding features (airport identity in one-hot and target-encoded forms), then swapping the model class (Logistic Regression to Random Forest) to isolate the contribution of each change. The winning configuration was selected on validation AUC alone; the test set was touched exactly once, at the end.

## Findings

The final model achieves 0.6537 test AUC against a 0.5888 baseline (+6.5 points), and the experimental log reveals that this figure represents a ceiling: neither additional airport features nor a switch to Random Forest could push validation AUC above ~0.64. The lift is stable across both validation and test months, which means the model's contribution is not specific to a single calendar period. The absolute test AUC sits about 1.4 points above the February validation AUC (0.6399), consistent with February being operationally harder to predict due to winter weather variability.

Validation AUC plateaus near 0.64 across all four experiments. Adding airport identity — both as one-hot encodings and as target-encoded delay rates — does not move the needle beyond what carrier and temporal features already provide, suggesting airport effects are largely absorbed by carrier and hour-of-day. Switching from Logistic Regression to Random Forest recovers a small amount but does not break the ceiling. The train/validation gap remains small throughout, ruling out overfitting as the limiting factor. The ceiling is set by information content, not model capacity.

Meaningful gains beyond ~0.64 AUC would require features not present in BTS schedule data: real-time weather observations and forecasts (METAR/TAF), aircraft rotation state (whether the inbound aircraft is already delayed), and upstream network congestion patterns.

![Model performance trajectory](outputs/model_performance_trajectory.png)

![Validation AUC by experiment](outputs/experiment_performance.png)

## Setup

```bash
git clone <repo>
cd flight-delay-predictor
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Download BTS On-Time Performance data for Jan, Feb, Mar 2024 into data/raw/
# Expected filenames:
#   Reporting_Carrier_On_Time_Performance_Jan_2024.csv
#   Reporting_Carrier_On_Time_Performance_Feb_2024.csv
#   Reporting_Carrier_On_Time_Performance_Mar_2024.csv
python -m src.train
python -m src.final_evaluation
```

## Directory Layout

```
flight-delay-predictor/
├── data/
│   ├── raw/                        # BTS CSVs (Jan, Feb, Mar 2024); not committed
│   └── processed/                  # Intermediate artifacts (auto-generated)
├── notebooks/
│   ├── 01_explore.ipynb            # Exploratory data analysis
│   └── 02_results.ipynb            # Experiment results and charts
├── outputs/
│   ├── experiments.csv             # One row per training run; mirrors git history
│   ├── final_evaluation.txt        # Test-set results for the winning model
│   ├── experiment_performance.png  # Val AUC by experiment
│   ├── model_performance_trajectory.png
│   └── models/
│       └── model_00{1..4}.pkl      # Serialized model for each experiment
├── src/
│   ├── config.py                   # Paths, random seed, month assignments, delay threshold
│   ├── data.py                     # Loads BTS CSVs and returns train/val/test DataFrames
│   ├── features.py                 # Feature engineering (OHE, cyclical encoding, flags)
│   ├── baseline.py                 # Carrier+origin historical rate baseline
│   ├── experiments.py              # Appends a run row to experiments.csv
│   ├── evaluate.py                 # AUC computation helpers
│   ├── train.py                    # Training entry point (python -m src.train)
│   └── final_evaluation.py        # Evaluates best model on held-out test set
├── tests/
│   ├── test_features.py
├── requirements.txt
└── README.md
```

## Known Limitations

- Trained on US domestic winter flights (Jan–Mar 2024); generalization to summer schedules or international routes is unverified.
- No exogenous features (weather, aircraft rotation state, network congestion), which cap achievable AUC at roughly 0.64 with schedule-only inputs.
- The baseline is deliberately simple (carrier-plus-origin historical delay rate) to make model contribution interpretable. A stronger baseline (e.g., carrier-plus-route-plus-hour aggregates) would likely narrow but not close the gap; the +6.5-point lift should be read as a lower bound on the model's contribution over naive lookup.

## Reproducibility

All experiments use `RANDOM_SEED = 42` (set in `src/config.py`) and are passed explicitly to every stochastic component. Each row in `outputs/experiments.csv` records the run ID, timestamp, feature set, model type, train AUC, and validation AUC; it maps one-to-one to a git commit and a `.pkl` file in `outputs/models/`. To reproduce any intermediate experiment, check out the corresponding commit and run `python -m src.train`. To reproduce the final test evaluation, run `python -m src.final_evaluation` on the current HEAD; the script reads `FINAL_RUN_ID` from `src/config.py` to select the correct model artifact.
