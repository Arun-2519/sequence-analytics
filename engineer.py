"""
features/engineer.py — Full feature engineering for sequence data
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from typing import Optional


# ── Derived category mappings ──────────────────────────────────────────────
GREEN_VALUES = {1, 3, 5, 7, 9}
RED_VALUES   = {0, 2, 4, 6, 8}
SMALL_VALUES = {0, 1, 2, 3, 4}
BIG_VALUES   = {5, 6, 7, 8, 9}


def get_color(v: int) -> str:
    if v == 0:
        return "red_violet"
    if v == 5:
        return "green_violet"
    return "green" if v in GREEN_VALUES else "red"


def get_size(v: int) -> str:
    return "small" if v in SMALL_VALUES else "big"


def get_parity(v: int) -> str:
    return "odd" if v % 2 != 0 else "even"


# ── Main engineering function ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input: DataFrame with columns [period_number, result_value]
           sorted chronologically (oldest first).
    Output: DataFrame with all engineered features.
    Columns are built in a dict then concat'd once to avoid fragmentation.
    """
    df = df.copy().reset_index(drop=True)
    v  = df["result_value"]
    cols: dict = {}

    # ── Derived categories ────────────────────────────────────────────────
    color_series = v.apply(get_color)
    size_series  = v.apply(get_size)
    cols["color"]    = color_series
    cols["size"]     = size_series
    cols["parity"]   = v.apply(get_parity)
    cols["is_green"] = v.apply(lambda x: int(x in GREEN_VALUES))
    cols["is_big"]   = v.apply(lambda x: int(x in BIG_VALUES))
    cols["is_odd"]   = v.apply(lambda x: int(x % 2 != 0))

    # ── Lag features ─────────────────────────────────────────────────────
    for lag in [1, 2, 3, 5, 10]:
        cols[f"lag_{lag}"] = v.shift(lag)

    # ── Rolling statistics ────────────────────────────────────────────────
    for w in [5, 10, 20, 50, 100]:
        roll = v.rolling(w, min_periods=1)
        roll_max = roll.max()
        roll_min = roll.min()
        cols[f"roll_mean_{w}"]  = roll.mean()
        cols[f"roll_std_{w}"]   = roll.std().fillna(0)
        cols[f"roll_min_{w}"]   = roll_min
        cols[f"roll_max_{w}"]   = roll_max
        cols[f"roll_range_{w}"] = roll_max - roll_min

        for digit in range(10):
            cols[f"roll_freq_{digit}_w{w}"] = (
                v.rolling(w, min_periods=1)
                 .apply(lambda s, d=digit: (s == d).sum() / len(s), raw=True)
            )

        cols[f"roll_entropy_{w}"] = v.rolling(w, min_periods=2).apply(
            _rolling_entropy, raw=True
        )

    # ── Recent window stats ───────────────────────────────────────────────
    for w in [10, 20, 50, 100]:
        cols[f"recent_mean_{w}"] = v.rolling(w, min_periods=1).mean()
        cols[f"recent_std_{w}"]  = v.rolling(w, min_periods=1).std().fillna(0)

    # ── Streak features ───────────────────────────────────────────────────
    lag1 = v.shift(1)
    cols["streak_len"]        = _streak_lengths(v)
    cols["streak_same"]       = (lag1 == v).astype(int)
    cols["streak_color_same"] = (color_series.shift(1) == color_series).astype(int).fillna(0)
    cols["streak_size_same"]  = (size_series.shift(1) == size_series).astype(int).fillna(0)

    # ── Alternating patterns ─────────────────────────────────────────────
    cols["alternating_2"] = (
        (v != v.shift(1)) & (v.shift(1) != v.shift(2))
    ).astype(int).fillna(0)

    # ── Transition features ───────────────────────────────────────────────
    delta = v - v.shift(1)
    cols["delta"]      = delta
    cols["abs_delta"]  = delta.abs()
    cols["delta_sign"] = np.sign(delta.fillna(0))

    # ── Long-term statistics ──────────────────────────────────────────────
    g_mean = v.expanding().mean()
    cols["global_mean"]           = g_mean
    cols["global_std"]            = v.expanding().std().fillna(0)
    cols["global_freq_deviation"] = v - g_mean

    # ── Frequency deviation from uniform ─────────────────────────────────
    for w in [20, 50]:
        for digit in range(10):
            key = f"roll_freq_{digit}_w{w}"
            if key in cols:
                cols[f"freq_dev_{digit}_w{w}"] = cols[key] - 0.1

    # ── Autocorrelation proxy ─────────────────────────────────────────────
    cols["ac_lag1"] = v.rolling(20, min_periods=5).apply(
        lambda s: s.autocorr(lag=1) if len(s) >= 5 else 0, raw=False
    ).fillna(0)

    # ── Numeric encodings ─────────────────────────────────────────────────
    color_map = {"red": 0, "red_violet": 0, "green": 1, "green_violet": 1}
    cols["color_num"] = color_series.map(color_map)
    cols["size_num"]  = (size_series == "big").astype(int)

    # ── Concat all new columns at once ────────────────────────────────────
    extra = pd.DataFrame(cols, index=df.index)
    return pd.concat([df, extra], axis=1)


# ── Helpers ───────────────────────────────────────────────────────────────
def _rolling_entropy(s: np.ndarray) -> float:
    counts = np.bincount(s.astype(int), minlength=10)
    probs  = counts / counts.sum()
    probs  = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _streak_lengths(series: pd.Series) -> pd.Series:
    streaks = [0] * len(series)
    count = 1
    for i in range(1, len(series)):
        if series.iloc[i] == series.iloc[i - 1]:
            count += 1
        else:
            count = 1
        streaks[i] = count
    return pd.Series(streaks, index=series.index)


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all numeric feature columns (exclude identifiers and targets)."""
    exclude = {"id", "period_number", "result_value", "timestamp",
               "color", "size", "parity"}
    return [c for c in df.columns if c not in exclude
            and pd.api.types.is_numeric_dtype(df[c])]
