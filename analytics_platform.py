"""
platform.py — Top-level orchestrator: init, train, forecast, update
"""

import logging
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import pandas as pd
import yaml

from src.database import get_engine, get_session
from src.ingestion.parser import ingest_text, ingest_single
from src.features.engineer import engineer_features, get_feature_columns
from src.features.patterns import analyze_patterns
from src.models.trainer import load_data, build_dataset, train_all_models
from src.ensemble.engine import EnsembleEngine
from src.forecasting.engine import ForecastingEngine

logger = logging.getLogger(__name__)


class SequenceAnalyticsPlatform:
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        db_path     = self.config["database"]["path"]
        self.engine = get_engine(db_path)
        self.ensemble = EnsembleEngine(method=self.config.get("ensemble", {}).get("method", "weighted_average"))
        self.forecast_engine = ForecastingEngine(self.ensemble, self.engine)
        self._models_trained = False

    # ── Data ingestion ─────────────────────────────────────────────────────
    def ingest(self, raw_text: str):
        inserted, dupes, errors = ingest_text(raw_text, self.engine)
        logger.info(f"Ingested {inserted} records, {dupes} duplicates, {len(errors)} errors")
        return inserted, dupes, errors

    def add_single(self, period_number: str, result_value: int) -> bool:
        return ingest_single(period_number, result_value, self.engine)

    # ── Data loading ───────────────────────────────────────────────────────
    def get_data(self) -> pd.DataFrame:
        return load_data(self.engine)

    def get_count(self) -> int:
        with get_session(self.engine) as s:
            return s.execute(__import__("sqlalchemy").text("SELECT COUNT(*) FROM results")).scalar()

    # ── Analysis ───────────────────────────────────────────────────────────
    def analyze(self) -> Dict:
        df = self.get_data()
        if df.empty:
            return {}
        return analyze_patterns(df)

    # ── Training ───────────────────────────────────────────────────────────
    def train(self):
        result = train_all_models(self.engine, self.config)
        if result is None:
            return
        metrics, trained_models = result

        # Load models into ensemble
        self.ensemble.models.clear()
        BASELINE = {"Random_Baseline", "Frequency_Baseline", "Persistence_Baseline"}
        for name, model in trained_models.items():
            w = 0.3 if name in BASELINE else 1.0
            self.ensemble.add_model(name, model, w)

        self.ensemble.set_weights_from_metrics(metrics)
        self._models_trained = True
        logger.info("Training complete. Models loaded into ensemble.")
        return metrics

    # ── Forecasting ────────────────────────────────────────────────────────
    def forecast(self) -> Optional[Dict]:
        if not self._models_trained:
            logger.warning("Models not trained. Call train() first.")
            return None
        df = self.get_data()
        return self.forecast_engine.generate_forecast(df)

    # ── Continuous learning update ─────────────────────────────────────────
    def update(self, period_number: str, result_value: int, retrain: bool = True):
        """Add new observation and optionally retrain."""
        inserted = self.add_single(period_number, result_value)
        if inserted and retrain:
            self.train()
        return inserted
