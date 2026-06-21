"""
models/ml_models.py — Random Forest, XGBoost, LightGBM, CatBoost, LSTM, Markov
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)


# ── Base class ─────────────────────────────────────────────────────────────
class BasePredictor:
    name: str = "base"

    def fit(self, X: np.ndarray, y: np.ndarray):
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 10) probability array."""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


# ── Random Forest ─────────────────────────────────────────────────────────
class RandomForestPredictor(BasePredictor):
    name = "RandomForest"

    def __init__(self, **kwargs):
        from sklearn.ensemble import RandomForestClassifier
        self.model = RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", 8),
            random_state=kwargs.get("random_state", 42),
            n_jobs=-1,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return _pad_proba(proba, self.model.classes_)

    def feature_importances(self):
        return self.model.feature_importances_


# ── XGBoost ───────────────────────────────────────────────────────────────
class XGBoostPredictor(BasePredictor):
    name = "XGBoost"

    def __init__(self, **kwargs):
        from xgboost import XGBClassifier
        self.model = XGBClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            random_state=kwargs.get("random_state", 42),
            use_label_encoder=False,
            eval_metric="mlogloss",
            verbosity=0,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return _pad_proba(proba, self.model.classes_)


# ── LightGBM ──────────────────────────────────────────────────────────────
class LightGBMPredictor(BasePredictor):
    name = "LightGBM"

    def __init__(self, **kwargs):
        from lightgbm import LGBMClassifier
        self.model = LGBMClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            random_state=kwargs.get("random_state", 42),
            verbosity=-1,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return _pad_proba(proba, self.model.classes_)


# ── CatBoost ──────────────────────────────────────────────────────────────
class CatBoostPredictor(BasePredictor):
    name = "CatBoost"

    def __init__(self, **kwargs):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier(
            iterations=kwargs.get("iterations", 200),
            depth=kwargs.get("depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            random_seed=kwargs.get("random_seed", 42),
            verbose=0,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return _pad_proba(proba, self.model.classes_)


# ── LSTM ──────────────────────────────────────────────────────────────────
class LSTMPredictor(BasePredictor):
    name = "LSTM"

    def __init__(self, seq_len: int = 20, units=(64, 32), dropout: float = 0.2,
                 epochs: int = 30, batch_size: int = 32):
        self.seq_len    = seq_len
        self.units      = units
        self.dropout    = dropout
        self.epochs     = epochs
        self.batch_size = batch_size
        self.model      = None
        self._trained   = False

    def _build_model(self, n_features: int):
        import tensorflow as tf
        from tensorflow import keras
        inp = keras.Input(shape=(self.seq_len, n_features))
        x   = keras.layers.LSTM(self.units[0], return_sequences=len(self.units) > 1)(inp)
        x   = keras.layers.Dropout(self.dropout)(x)
        for u in self.units[1:]:
            x = keras.layers.LSTM(u)(x) if u != self.units[-1] else keras.layers.Dense(u, activation="relu")(x)
            x = keras.layers.Dropout(self.dropout)(x)
        out = keras.layers.Dense(10, activation="softmax")(x)
        m   = keras.Model(inputs=inp, outputs=out)
        m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    def _make_sequences(self, X, y=None):
        seqs, labels = [], []
        for i in range(self.seq_len, len(X) + 1):
            seqs.append(X[i - self.seq_len: i])
            if y is not None:
                labels.append(y[i - 1])
        Xs = np.array(seqs)
        return (Xs, np.array(labels)) if y is not None else Xs

    def fit(self, X, y):
        if len(X) < self.seq_len + 10:
            logger.warning("LSTM: insufficient data, skipping training")
            return self
        Xs, ys = self._make_sequences(X, y)
        n_features = X.shape[1] if len(X.shape) > 1 else 1
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
            Xs, ys = self._make_sequences(X, y)
            n_features = 1
        if self.model is None:
            self.model = self._build_model(n_features)
        self.model.fit(
            Xs, ys,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            validation_split=0.1,
        )
        self._trained = True
        return self

    def predict_proba(self, X):
        if not self._trained or self.model is None:
            return np.full((1, 10), 0.1)
        if len(X.shape) == 1:
            X = X.reshape(-1, 1)
        if len(X) < self.seq_len:
            return np.full((1, 10), 0.1)
        seq = X[-self.seq_len:][np.newaxis, ...]
        return self.model.predict(seq, verbose=0)


# ── Markov Chain ──────────────────────────────────────────────────────────
class MarkovPredictor(BasePredictor):
    name = "Markov"

    def __init__(self, order: int = 2):
        self.order = order
        self.trans: Dict[tuple, np.ndarray] = {}
        self._last_seq: Optional[np.ndarray] = None

    def fit(self, X, y):
        # y contains the sequence values; X is ignored
        seq = y.astype(int)
        self.trans = {}
        for i in range(self.order, len(seq)):
            state = tuple(seq[i - self.order: i])
            if state not in self.trans:
                self.trans[state] = np.zeros(10)
            self.trans[state][seq[i]] += 1
        # Normalise
        for state in self.trans:
            total = self.trans[state].sum()
            if total > 0:
                self.trans[state] /= total
        self._last_seq = seq
        return self

    def predict_proba_from_state(self, state: tuple) -> np.ndarray:
        if state in self.trans:
            return self.trans[state].copy()
        # Back-off: try shorter orders
        for order in range(self.order - 1, 0, -1):
            short_state = state[-order:]
            matches = [v for k, v in self.trans.items() if k[-order:] == short_state]
            if matches:
                return np.mean(matches, axis=0)
        return np.full(10, 0.1)

    def predict_proba(self, X):
        # X's last rows represent the recent history (lag features)
        # Use last `order` values from first lag columns
        if self._last_seq is None or len(self._last_seq) < self.order:
            return np.full((1, 10), 0.1)
        state = tuple(self._last_seq[-self.order:].astype(int))
        return self.predict_proba_from_state(state).reshape(1, -1)

    def update(self, new_value: int):
        if self._last_seq is not None:
            self._last_seq = np.append(self._last_seq, new_value)


# ── Baseline models ───────────────────────────────────────────────────────
class RandomPredictor(BasePredictor):
    name = "Random_Baseline"

    def fit(self, X, y): return self

    def predict_proba(self, X):
        return np.full((len(X) if hasattr(X, '__len__') else 1, 10), 0.1)


class FrequencyPredictor(BasePredictor):
    name = "Frequency_Baseline"

    def __init__(self):
        self._proba = np.full(10, 0.1)

    def fit(self, X, y):
        counts = np.bincount(y.astype(int), minlength=10).astype(float)
        self._proba = counts / counts.sum()
        return self

    def predict_proba(self, X):
        n = len(X) if hasattr(X, '__len__') else 1
        return np.tile(self._proba, (n, 1))


class PersistencePredictor(BasePredictor):
    name = "Persistence_Baseline"

    def __init__(self):
        self._last = None

    def fit(self, X, y):
        self._last = int(y[-1])
        return self

    def predict_proba(self, X):
        n = len(X) if hasattr(X, '__len__') else 1
        p = np.full(10, 0.01)
        if self._last is not None:
            p[self._last] = 0.91
        return np.tile(p, (n, 1))


# ── Helper ─────────────────────────────────────────────────────────────────
def _pad_proba(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Ensure (n, 10) shape even when not all classes appear in training."""
    n = proba.shape[0]
    full = np.zeros((n, 10))
    for i, cls in enumerate(classes):
        full[:, int(cls)] = proba[:, i]
    return full
