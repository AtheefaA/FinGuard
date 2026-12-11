"""Monitoring and segmentation maths for FinGuard (no Streamlit imports)."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_STABLE = 0.10
PSI_SIGNIFICANT = 0.25
MIN_DRIFT_SAMPLES = 30
SEGMENT_ORDER = ["Low Risk", "Medium Risk", "High Risk"]


# ---------------------------------------------------------------
# Drift
# ---------------------------------------------------------------

def population_stability_index(reference, current, bins=10):
    """PSI using quantile bins taken from the reference distribution."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(ref) < 2 or len(cur) < 1:
        return np.nan

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        # Near-constant reference feature: compare share of the dominant value.
        ref_share = np.mean(ref == edges[0])
        cur_share = np.mean(cur == edges[0])
        parts = [(ref_share, cur_share), (1 - ref_share, 1 - cur_share)]
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        ref_share = np.histogram(ref, bins=edges)[0] / len(ref)
        cur_share = np.histogram(cur, bins=edges)[0] / len(cur)
        parts = list(zip(ref_share, cur_share))

    eps = 1e-4
    return float(
        sum(
            (max(c, eps) - max(r, eps)) * np.log(max(c, eps) / max(r, eps))
            for r, c in parts
        )
    )


def drift_status(psi_value):
    if pd.isna(psi_value):
        return "No data"
    if psi_value < PSI_STABLE:
        return "Stable"
    if psi_value < PSI_SIGNIFICANT:
        return "Moderate shift"
    return "Significant shift"


def feature_drift(reference_df, current_df, feature_names):
    rows = []
    for name in feature_names:
        if name not in reference_df.columns or name not in current_df.columns:
            continue
        ref = pd.to_numeric(reference_df[name], errors="coerce").dropna()
        cur = pd.to_numeric(current_df[name], errors="coerce").dropna()
        if ref.empty or cur.empty:
            continue
        ks = ks_2samp(ref, cur)
        psi_value = population_stability_index(ref, cur)
        rows.append(
            {
                "Feature": name,
                "PSI": psi_value,
                "KS statistic": float(ks.statistic),
                "KS p-value": float(ks.pvalue),
                "Reference mean": float(ref.mean()),
                "Current mean": float(cur.mean()),
                "Status": drift_status(psi_value),
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values("PSI", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------
# Performance
# ---------------------------------------------------------------

def calibration_table(y_true, y_prob, bins=10):
    frame = pd.DataFrame(
        {"y": np.asarray(y_true).astype(int), "p": np.asarray(y_prob, dtype=float)}
    )
    frame["bin"] = pd.cut(frame["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    grouped = (
        frame.groupby("bin", observed=True)
        .agg(predicted=("p", "mean"), actual=("y", "mean"), customers=("y", "size"))
        .reset_index(drop=True)
    )
    return grouped


def threshold_sweep(y_true, y_prob, thresholds=None):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    rows = []
    for t in thresholds:
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision == precision and recall == recall and (precision + recall) > 0
            else np.nan
        )
        rows.append(
            {
                "Threshold": float(t),
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Flagged share": float(pred.mean()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------

def assign_segments(probabilities, low_limit, high_limit):
    """Low < low_limit <= Medium < high_limit <= High (same rule as the app bands)."""
    return pd.cut(
        pd.Series(probabilities),
        bins=[-np.inf, low_limit, high_limit, np.inf],
        labels=SEGMENT_ORDER,
        right=False,
    )


def segment_profile(frame, feature_names, segment_col="Segment"):
    """Segment means as z-scores against the whole portfolio."""
    overall_mean = frame[feature_names].mean()
    overall_std = frame[feature_names].std(ddof=0).replace(0, np.nan)
    means = (
        frame.groupby(segment_col, observed=False)[feature_names]
        .mean()
        .reindex(SEGMENT_ORDER)
    )
    zscores = (means - overall_mean) / overall_std
    return means, zscores.fillna(0.0)


# ---------------------------------------------------------------
# Prediction trends
# ---------------------------------------------------------------

def bucket_timestamps(timestamps, frequency):
    stamps = pd.to_datetime(timestamps)
    if frequency == "Hourly":
        return stamps.dt.floor("h")
    if frequency == "Weekly":
        return stamps.dt.to_period("W").dt.start_time
    return stamps.dt.floor("D")


def prediction_trend(history_frame, frequency="Daily"):
    if history_frame.empty:
        return pd.DataFrame()
    working = history_frame.copy()
    working["period"] = bucket_timestamps(working["created_at"], frequency)
    trend = (
        working.groupby("period")
        .agg(
            predictions=("id", "size"),
            avg_probability=("probability", "mean"),
            high_risk_share=("risk_level", lambda s: float(np.mean(s == "High"))),
        )
        .reset_index()
    )
    return trend