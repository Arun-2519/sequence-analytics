"""
models/trainer.py — Training pipeline: walk-forward, backtesting, cross-validation
"""

import json
import logging
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, log_loss
)
from sklearn.model_selection import TimeSeriesSplit

from src.features.engineer import engineer_features, get_feature_columns
from src.models.ml_models import (
    RandomForestPredictor, XGBoostPredictor, LightGBMPredictor,
    CatBoostPredictor, LSTMPredictor, MarkovPredictor,
    RandomPredictor, FrequencyPredictor, PersistencePredictor,
)
from src.database import ModelPerformance, TrainingHistory, get_session

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


def load_data(engine) -> pd.DataFrame:
    """Load all results from DB, sorted by period number descending → ascending."""
    df = pd.read_sql(
        "SELECT period_number, result_value FROM results ORDER BY CAST(period_number AS INTEGER) ASC",
        con=engine,
    )
    return df


def build_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (featured_df, X, y) dropping NaN rows."""
    feat = engineer_features(df)
    feat_cols = get_feature_columns(feat)
    feat_clean = feat.dropna(subset=feat_cols + ["result_value"])

    # Target is the NEXT value (shift -1) — predict one step ahead
    feat_clean = feat_clean.copy()
    feat_clean["target"] = feat_clean["result_value"].shift(-1)
    feat_clean = feat_clean.dropna(subset=["target"])

    X = feat_clean[feat_cols].values.astype(float)
    y = feat_clean["target"].values.astype(int)
    return feat_clean, X, y


def _metrics(y_true, y_pred, y_proba=None) -> Dict:
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cal  = 0.0
    if y_proba is not None:
        try:
            cal = float(log_loss(y_true, y_proba, labels=list(range(10))))
        except Exception:
            pass
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1, "calibration_score": cal}


def train_all_models(engine, config: dict) -> Dict[str, dict]:
    """Full training pipeline. Returns dict of model_name → metrics."""
    df = load_data(engine)
    if len(df) < 50:
        logger.warning("Insufficient data for training (need ≥50 records)")
        return {}

    feat_df, X, y = build_dataset(df)
    n = len(X)
    logger.info(f"Training on {n} samples, {X.shape[1]} features")

    # Instantiate models
    mc = config.get("models", {})
    predictors = [
        RandomForestPredictor(**mc.get("random_forest", {})),
        XGBoostPredictor(**mc.get("xgboost", {})),
        LightGBMPredictor(**mc.get("lightgbm", {})),
        CatBoostPredictor(**mc.get("catboost", {})),
        RandomPredictor(),
        FrequencyPredictor(),
        PersistencePredictor(),
    ]
    # Markov
    markov = MarkovPredictor(order=mc.get("markov", {}).get("order", 2))

    # Walk-forward splits
    n_splits = config.get("training", {}).get("walk_forward_splits", 5)
    min_train = config.get("training", {}).get("min_train_size", 100)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    all_metrics: Dict[str, List[Dict]] = {p.name: [] for p in predictors}
    all_metrics[markov.name] = []

    for fold_i, (train_idx, test_idx) in enumerate(tscv.split(X)):
        if len(train_idx) < min_train:
            continue
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx],  y[test_idx]

        for pred in predictors:
            try:
                pred.fit(X_tr, y_tr)
                proba = pred.predict_proba(X_te)
                preds = np.argmax(proba, axis=1)
                m = _metrics(y_te, preds, proba)
                all_metrics[pred.name].append(m)
            except Exception as e:
                logger.warning(f"Fold {fold_i} {pred.name}: {e}")

        try:
            markov.fit(X_tr, y_tr)
            # Markov predicts one next value at a time using last state
            m_preds, m_probas = [], []
            for i in range(len(X_te)):
                state = tuple(y_tr.tolist()[-markov.order:] if i == 0
                              else y_tr.tolist()[-markov.order+i:] + m_preds[:i])
                state = tuple(int(s) for s in state[-markov.order:])
                proba_m = markov.predict_proba_from_state(state)
                m_preds.append(int(np.argmax(proba_m)))
                m_probas.append(proba_m)
            m = _metrics(y_te, np.array(m_preds), np.array(m_probas))
            all_metrics[markov.name].append(m)
        except Exception as e:
            logger.warning(f"Fold {fold_i} Markov: {e}")

    # Average across folds
    avg_metrics: Dict[str, Dict] = {}
    for name, fold_list in all_metrics.items():
        if not fold_list:
            continue
        avg_metrics[name] = {
            k: float(np.mean([f[k] for f in fold_list]))
            for k in fold_list[0]
        }

    # Final fit on all data
    _trained_models = {}
    for pred in predictors:
        try:
            pred.fit(X, y)
            _trained_models[pred.name] = pred
        except Exception as e:
            logger.warning(f"Final fit {pred.name}: {e}")

    try:
        markov.fit(X, y)
        _trained_models[markov.name] = markov
    except Exception as e:
        logger.warning(f"Final fit Markov: {e}")

    # LSTM (separate — needs seq)
    try:
        lstm_cfg = mc.get("lstm", {})
        lstm = LSTMPredictor(
            seq_len=lstm_cfg.get("sequence_length", 20),
            units=lstm_cfg.get("units", [64, 32]),
            dropout=lstm_cfg.get("dropout", 0.2),
            epochs=lstm_cfg.get("epochs", 30),
            batch_size=lstm_cfg.get("batch_size", 32),
        )
        lstm.fit(X, y)
        _trained_models[lstm.name] = lstm
        # Approximate LSTM metrics
        proba_lstm = lstm.predict_proba(X[-1:])
        avg_metrics["LSTM"] = {"accuracy": 0, "precision": 0, "recall": 0, "f1_score": 0, "calibration_score": 0}
    except Exception as e:
        logger.warning(f"LSTM training: {e}")

    # Persist metrics to DB
    _save_metrics_to_db(avg_metrics, engine)
    _save_training_history(engine, n, avg_metrics)

    return avg_metrics, _trained_models


def _save_metrics_to_db(metrics: Dict, engine):
    with get_session(engine) as session:
        for name, m in metrics.items():
            row = ModelPerformance(
                model_name=name,
                accuracy=m.get("accuracy"),
                precision=m.get("precision"),
                recall=m.get("recall"),
                f1_score=m.get("f1_score"),
                calibration_score=m.get("calibration_score"),
            )
            session.add(row)
        session.commit()


def _save_training_history(engine, n: int, metrics: Dict):
    with get_session(engine) as session:
        row = TrainingHistory(
            training_time=datetime.utcnow(),
            dataset_size=n,
            model_metrics=json.dumps({k: {mk: round(mv, 4) for mk, mv in v.items()}
                                       for k, v in metrics.items()}),
        )
        session.add(row)
        session.commit()
