"""
features/patterns.py — Pattern analysis engine
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any


def analyze_patterns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive pattern analysis on a sequence DataFrame.
    df must contain 'result_value' column, sorted chronologically.
    """
    v = df["result_value"].values
    n = len(v)
    results: Dict[str, Any] = {}

    # ── Frequency analysis ────────────────────────────────────────────────
    counts = np.bincount(v, minlength=10)
    freq   = counts / n
    results["digit_counts"]       = {str(i): int(counts[i]) for i in range(10)}
    results["digit_frequencies"]  = {str(i): round(float(freq[i]), 4) for i in range(10)}

    # ── Derived category distributions ───────────────────────────────────
    results["color_dist"] = {
        "green": int(np.isin(v, [1,3,5,7,9]).sum()),
        "red":   int(np.isin(v, [0,2,4,6,8]).sum()),
    }
    results["size_dist"] = {
        "small": int((v <= 4).sum()),
        "big":   int((v >= 5).sum()),
    }
    results["parity_dist"] = {
        "odd":  int((v % 2 != 0).sum()),
        "even": int((v % 2 == 0).sum()),
    }

    # ── Transition matrix (10x10) ─────────────────────────────────────────
    trans = np.zeros((10, 10), dtype=int)
    for i in range(len(v) - 1):
        trans[v[i]][v[i+1]] += 1
    results["transition_counts"] = trans.tolist()

    row_sums = trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    results["transition_probs"] = (trans / row_sums).tolist()

    # ── Streak analysis ───────────────────────────────────────────────────
    streaks = _compute_streaks(v)
    results["max_streak"]    = int(max(streaks)) if streaks else 0
    results["mean_streak"]   = float(np.mean(streaks)) if streaks else 0
    results["streak_hist"]   = {str(k): int(v_) for k, v_ in
                                 zip(*np.unique(streaks, return_counts=True))} if streaks else {}

    # ── Entropy ───────────────────────────────────────────────────────────
    probs = freq[freq > 0]
    results["entropy"]         = float(-np.sum(probs * np.log2(probs)))
    results["max_entropy"]     = float(np.log2(10))
    results["entropy_ratio"]   = results["entropy"] / results["max_entropy"]

    # ── Randomness tests ─────────────────────────────────────────────────
    results["chi_square"]   = _chi_square_test(v)
    results["runs_test"]    = _runs_test(v)
    results["autocorr"]     = _autocorrelation(v)

    # ── Rolling window stats ──────────────────────────────────────────────
    results["rolling_stats"] = _rolling_statistics(v)

    # ── Distribution stability ────────────────────────────────────────────
    results["distribution_stability"] = _distribution_stability(v)

    # ── Overall randomness verdict ────────────────────────────────────────
    results["randomness_verdict"] = _randomness_verdict(results)

    return results


def _compute_streaks(v: np.ndarray):
    if len(v) == 0:
        return []
    streaks, count = [], 1
    for i in range(1, len(v)):
        if v[i] == v[i-1]:
            count += 1
        else:
            streaks.append(count)
            count = 1
    streaks.append(count)
    return streaks


def _chi_square_test(v: np.ndarray) -> Dict[str, Any]:
    n = len(v)
    observed = np.bincount(v, minlength=10)
    expected = np.full(10, n / 10)
    chi2, p = stats.chisquare(observed, expected)
    return {
        "statistic": round(float(chi2), 4),
        "p_value":   round(float(p), 4),
        "significant": bool(p < 0.05),
        "interpretation": "Non-uniform distribution detected" if p < 0.05 else "Uniform distribution (no bias detected)",
    }


def _runs_test(v: np.ndarray) -> Dict[str, Any]:
    """Wald-Wolfowitz runs test around the median."""
    median = np.median(v)
    binary = (v > median).astype(int)
    runs = 1 + np.sum(binary[1:] != binary[:-1])
    n1 = binary.sum()
    n2 = len(binary) - n1
    if n1 == 0 or n2 == 0:
        return {"runs": int(runs), "p_value": 1.0, "significant": False,
                "interpretation": "Cannot compute (constant sequence)"}
    mu    = 2 * n1 * n2 / (n1 + n2) + 1
    sigma = np.sqrt(2 * n1 * n2 * (2*n1*n2 - n1 - n2) /
                    ((n1+n2)**2 * (n1+n2-1))) if (n1+n2) > 1 else 1
    z     = (runs - mu) / sigma if sigma > 0 else 0
    p     = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "runs": int(runs),
        "z_statistic": round(float(z), 4),
        "p_value":     round(float(p), 4),
        "significant": bool(p < 0.05),
        "interpretation": "Non-random sequence detected" if p < 0.05 else "Sequence appears random",
    }


def _autocorrelation(v: np.ndarray, max_lag: int = 10) -> Dict[str, Any]:
    acf = {}
    s = pd.Series(v)
    for lag in range(1, min(max_lag+1, len(v))):
        acf[lag] = round(float(s.autocorr(lag=lag)), 4)
    max_abs = max(abs(x) for x in acf.values()) if acf else 0
    return {
        "acf": acf,
        "max_abs_autocorr": round(max_abs, 4),
        "significant_lags": [k for k, x in acf.items() if abs(x) > 2/np.sqrt(len(v))],
    }


def _rolling_statistics(v: np.ndarray) -> Dict[str, Any]:
    result = {}
    s = pd.Series(v)
    for w in [10, 20, 50]:
        if len(v) < w:
            continue
        roll = s.rolling(w)
        result[f"w{w}"] = {
            "mean_of_means":  round(float(roll.mean().mean()), 4),
            "std_of_means":   round(float(roll.mean().std()), 4),
            "mean_of_stds":   round(float(roll.std().mean()), 4),
        }
    return result


def _distribution_stability(v: np.ndarray) -> Dict[str, Any]:
    """Compare first half vs second half distribution."""
    if len(v) < 20:
        return {"stable": True, "note": "Too few samples"}
    mid = len(v) // 2
    first_half  = np.bincount(v[:mid],  minlength=10) / mid
    second_half = np.bincount(v[mid:],  minlength=10) / (len(v) - mid)
    ks_stat     = float(np.max(np.abs(np.cumsum(first_half) - np.cumsum(second_half))))
    drift       = float(np.mean(np.abs(first_half - second_half)))
    return {
        "ks_statistic": round(ks_stat, 4),
        "mean_drift":   round(drift, 4),
        "stable":       bool(ks_stat < 0.15),
        "note":         "Distribution appears stable" if ks_stat < 0.15 else "Possible distribution shift detected",
    }


def _randomness_verdict(r: Dict[str, Any]) -> Dict[str, Any]:
    signals = []
    if r["chi_square"]["significant"]:
        signals.append("Chi-square test: digit frequency bias")
    if r["runs_test"]["significant"]:
        signals.append("Runs test: non-random ordering")
    if r["autocorr"]["significant_lags"]:
        signals.append(f"Autocorrelation at lags {r['autocorr']['significant_lags']}")
    if not r["distribution_stability"]["stable"]:
        signals.append("Distribution instability detected")

    entropy_ratio = r["entropy_ratio"]
    if entropy_ratio > 0.97:
        signals_entropy = "Entropy near maximum — high randomness"
    elif entropy_ratio > 0.90:
        signals_entropy = "Moderate entropy"
    else:
        signals_entropy = "Low entropy — significant digit bias"

    return {
        "predictive_signal_exists": len(signals) > 0,
        "behaves_randomly": len(signals) == 0 and entropy_ratio > 0.95,
        "signals_detected": signals,
        "entropy_assessment": signals_entropy,
        "summary": (
            f"{len(signals)} statistical anomalies detected. "
            + ("Some predictive structure may exist." if signals else "Sequence appears consistent with randomness.")
        ),
    }
