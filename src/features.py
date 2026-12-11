"""Leakage-safe trailing-window features, computed independently within engines."""
import numpy as np
import pandas as pd
from .preprocessing import ID_COLS, SETTING_COLS, SENSOR_COLS

FEATURE_COLS = [f"{s}_{stat}" for s in SENSOR_COLS for stat in ("mean", "std", "slope")] + SETTING_COLS

def _slope(values):
    if len(values) < 2: return 0.0
    # Closed-form least-squares slope avoids solving a matrix for every window.
    x = np.arange(len(values), dtype=float)
    centered_x = x - x.mean()
    return float(np.dot(centered_x, values - values.mean()) / np.dot(centered_x, centered_x))

def make_features(frame, window=20, include_target=False):
    """Create one feature vector per cycle from current/trailing sensor data only."""
    if window < 2: raise ValueError("window must be at least 2 cycles")
    df = frame.sort_values(ID_COLS).reset_index(drop=True).copy()
    if include_target and "rul" not in df: raise ValueError("include_target=True requires a rul column")
    pieces = []
    # Pandas performs each trailing operation in native code, separately per engine.
    # Slope is the rolling least-squares slope against cycle number.
    for _, group in df.groupby("engine_id", sort=True):
        part = group.loc[:, ID_COLS + SETTING_COLS].copy()
        cycles = group["cycle"].astype(float)
        n = cycles.rolling(window, min_periods=1).count()
        sx = cycles.rolling(window, min_periods=1).sum()
        sx2 = (cycles * cycles).rolling(window, min_periods=1).sum()
        denom = sx2 - sx * sx / n
        for col in SENSOR_COLS:
            values = group[col].astype(float)
            roll = values.rolling(window, min_periods=1)
            mean = roll.mean(); std = roll.std(ddof=0)
            sy = roll.sum(); sxy = (cycles * values).rolling(window, min_periods=1).sum()
            slope = (sxy - sx * sy / n) / denom.replace(0, np.nan)
            part[f"{col}_mean"] = mean.to_numpy()
            part[f"{col}_std"] = std.fillna(0).to_numpy()
            part[f"{col}_slope"] = slope.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy()
        if include_target: part["rul"] = group["rul"].astype(float).to_numpy()
        pieces.append(part)
    result = pd.concat(pieces, ignore_index=True)
    return result[["engine_id", "cycle"] + FEATURE_COLS + (["rul"] if include_target else [])]
