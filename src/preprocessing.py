"""C-MAPSS loading, validation, RUL labels and window feature preparation."""
from pathlib import Path
import numpy as np
import pandas as pd

ID_COLS = ["engine_id", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = ID_COLS + SETTING_COLS + SENSOR_COLS

def load_cmapss(data_dir="dataset/raw", subset="FD001"):
    """Load whitespace-delimited NASA train, test, and test RUL files."""
    root = Path(data_dir)
    paths = [root / f"{kind}_{subset}.txt" for kind in ("train", "test")]
    rul_path = root / f"RUL_{subset}.txt"
    missing = [str(p) for p in paths + [rul_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing C-MAPSS file(s): " + ", ".join(missing) +
            ". Download the NASA archive and place the extracted files in dataset/raw/.")
    train = pd.read_csv(paths[0], sep=r"\s+", header=None, names=ALL_COLS)
    test = pd.read_csv(paths[1], sep=r"\s+", header=None, names=ALL_COLS)
    actual_rul = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["actual_rul"])
    for name, frame in (("train", train), ("test", test)):
        if frame.isna().any().any():
            raise ValueError(f"{name} dataset contains missing or malformed values")
        if (frame["cycle"] < 1).any() or (frame["engine_id"] < 1).any():
            raise ValueError(f"{name} dataset contains invalid identifiers")
    if test.engine_id.nunique() != len(actual_rul):
        raise ValueError("Test engine count does not match the actual RUL file")
    return train, test, actual_rul

def add_training_rul(train, cap=None):
    """RUL at row t is engine's last cycle minus t; optional cap is explicit."""
    out = train.copy()
    final = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = final - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=float(cap))
    return out

def add_test_rul(test, actual_rul):
    """Assign row-level test RUL from terminal-cycle RUL supplied by NASA."""
    out = test.copy()
    terminal = out.groupby("engine_id")["cycle"].max().sort_index()
    if len(terminal) != len(actual_rul):
        raise ValueError("Test engine count does not match RUL labels")
    values = dict(zip(terminal.index, actual_rul.actual_rul.astype(float)))
    out["rul"] = out.apply(lambda r: values[r.engine_id] + terminal[r.engine_id] - r.cycle, axis=1)
    return out

def constant_sensor_report(train, tolerance=1e-8):
    """Return exact constant and near-constant sensor summaries."""
    rows = []
    for col in SENSOR_COLS:
        span = float(train[col].max() - train[col].min())
        std = float(train[col].std())
        rows.append({"sensor": col, "std": std, "range": span,
                     "constant": span <= tolerance, "near_constant": std <= tolerance})
    return pd.DataFrame(rows)

def terminal_rows(frame):
    """Last observed row per engine, preserving engine-id order."""
    return frame.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1).sort_values("engine_id")
