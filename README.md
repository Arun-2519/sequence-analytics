# Sequence Analytics & Forecasting Research Platform

A production-grade Python platform for ingesting historical digit sequences (0–9), analyzing statistical properties, training multiple ML models, and generating probability forecasts for the next value.

---

## Architecture

```
sequence_analytics/
├── dashboard.py              # Streamlit UI (main entry point)
├── platform.py               # Top-level orchestrator
├── cli.py                    # Command-line interface
├── config.yaml               # All tunable parameters
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── src/
    ├── database.py           # SQLAlchemy models + schema
    ├── ingestion/
    │   └── parser.py         # Alternating-line parser
    ├── features/
    │   ├── engineer.py       # Full feature engineering
    │   └── patterns.py       # Pattern & randomness analysis engine
    ├── models/
    │   ├── ml_models.py      # RF, XGBoost, LightGBM, CatBoost, LSTM, Markov
    │   └── trainer.py        # Walk-forward training pipeline
    ├── ensemble/
    │   └── engine.py         # Weighted ensemble + calibration
    ├── forecasting/
    │   └── engine.py         # Forecast generation + persistence
    └── evaluation/
        └── tracker.py        # Performance tracking + leaderboard
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the dashboard

```bash
streamlit run dashboard.py
```

Open [http://localhost:8501](http://localhost:8501)

### 3. Docker (recommended for production)

```bash
docker-compose up --build
```

---

## Input Format

Paste or provide data in alternating-line format:

```
2606212186
4
2606212185
2
2606212184
7
2606212183
6
```

- Odd lines: Period Number (unique identifier, numeric string)
- Even lines: Result Value (0–9)

The parser ignores blank lines, validates ranges, and reports malformed entries.

---

## CLI Usage

```bash
# Import data from file
python cli.py ingest --file path/to/data.txt

# Train all models
python cli.py train

# Generate forecast
python cli.py forecast

# Run pattern analysis
python cli.py analyze

# Add single observation (with auto-retrain)
python cli.py add --period 2606212190 --value 7

# Add without retraining
python cli.py add --period 2606212191 --value 3 --no-retrain
```

---

## Feature Engineering

Over 200 engineered features including:

| Category          | Examples                                              |
|-------------------|-------------------------------------------------------|
| Lag features      | lag_1, lag_2, lag_3, lag_5, lag_10                   |
| Rolling stats     | roll_mean_5/10/20/50/100, roll_std, roll_range        |
| Rolling frequency | roll_freq_0_w10 … roll_freq_9_w100                   |
| Rolling entropy   | roll_entropy_5/10/20/50/100                           |
| Streak features   | streak_len, streak_same, streak_color_same            |
| Transition        | delta, abs_delta, delta_sign                          |
| Category derived  | is_green, is_big, is_odd, color_num, size_num         |
| Long-term         | global_mean, global_std, global_freq_deviation        |
| Autocorrelation   | ac_lag1 (20-window rolling)                           |

---

## Models

| Model              | Type              | Notes                              |
|--------------------|-------------------|------------------------------------|
| Random Forest      | Ensemble Trees    | 200 estimators, depth 8            |
| XGBoost            | Gradient Boosting | 200 rounds, lr 0.05                |
| LightGBM           | Gradient Boosting | Fast, low memory                   |
| CatBoost           | Gradient Boosting | Handles categoricals natively      |
| LSTM               | Neural Network    | Sequence-to-one, 2-layer, dropout  |
| Markov Chain       | Probabilistic     | Order-2 with back-off              |
| Random Baseline    | Baseline          | Uniform 10% each digit             |
| Frequency Baseline | Baseline          | Empirical digit frequencies        |
| Persistence        | Baseline          | Predict last seen value            |

Training uses **walk-forward cross-validation** (TimeSeriesSplit) to prevent data leakage.

---

## Derived Categories

| Digit | Color        | Size  | Parity |
|-------|--------------|-------|--------|
| 0     | Red + Violet | Small | Even   |
| 1     | Green        | Small | Odd    |
| 2     | Red          | Small | Even   |
| 3     | Green        | Small | Odd    |
| 4     | Red          | Small | Even   |
| 5     | Green+Violet | Big   | Odd    |
| 6     | Red          | Big   | Even   |
| 7     | Green        | Big   | Odd    |
| 8     | Red          | Big   | Even   |
| 9     | Green        | Big   | Odd    |

---

## Randomness Tests

| Test             | Method                  | Null Hypothesis             |
|------------------|-------------------------|-----------------------------|
| Chi-Square       | Pearson χ²              | Uniform digit distribution  |
| Runs Test        | Wald-Wolfowitz          | Random ordering             |
| Autocorrelation  | Pearson, lags 1–10      | No serial correlation       |
| Entropy          | Shannon bits            | Max entropy = log₂(10)      |
| Stability        | KS, half-split          | Stable distribution         |

---

## Forecast Output Example

```json
{
  "predicted_value": 7,
  "confidence_score": 0.182,
  "top_candidates": [
    {"rank": 1, "value": 7, "probability": 0.182},
    {"rank": 2, "value": 9, "probability": 0.147},
    {"rank": 3, "value": 5, "probability": 0.138},
    {"rank": 4, "value": 3, "probability": 0.121}
  ],
  "derived": {
    "color": {"green": 0.588, "red": 0.412},
    "size":  {"big": 0.467, "small": 0.533},
    "parity": {"odd": 0.588, "even": 0.412}
  },
  "strength": {
    "value": "Medium",
    "color": "Strong",
    "size":  "Weak"
  }
}
```

---

## Database Schema

| Table              | Key Columns                                                   |
|--------------------|---------------------------------------------------------------|
| results            | id, period_number, result_value, timestamp                    |
| predictions        | prediction_id, predicted_value, probability_distribution, confidence_score |
| model_performance  | model_name, accuracy, precision, recall, f1_score, calibration_score |
| training_history   | training_time, dataset_size, model_metrics (JSON)             |

---

## Configuration

All parameters in `config.yaml`. Key sections:

- `database.path` — SQLite file location
- `models.*` — Hyperparameters per model
- `training.walk_forward_splits` — Number of CV folds
- `forecasting.confidence_thresholds` — Weak/Medium/Strong cutoffs

---

## Notes on Predictability

Digit sequences from lotteries, random generators, or similar sources are typically **statistically indistinguishable from random**. This platform rigorously tests for predictive structure and reports it honestly. If all statistical tests pass (p > 0.05) and entropy is near maximum, the system will correctly report that no meaningful signal exists — which is the scientifically correct answer.

The platform is most valuable for:
- Verifying or disproving claimed predictability
- Detecting subtle distribution biases in allegedly fair sources  
- Understanding sequence properties through visualization
- Benchmarking forecasting models against random baselines
