"""Training, engine-wise validation, final fitting and terminal prediction."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import make_features, FEATURE_COLS
from .preprocessing import terminal_rows

def train_models(labeled_train, window=20, random_state=42):
    features = make_features(labeled_train, window, include_target=True)
    X, y, groups = features[FEATURE_COLS], features.rul, features.engine_id
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state).split(X, y, groups))
    candidates = {"Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.8, n_jobs=-1, random_state=random_state)}
    rows = []
    for name, model in candidates.items():
        model.fit(X.iloc[tr], y.iloc[tr]); pred = model.predict(X.iloc[va])
        rows.append({"model": name, "MAE": mean_absolute_error(y.iloc[va], pred), "RMSE": np.sqrt(mean_squared_error(y.iloc[va], pred))})
    metrics = pd.DataFrame(rows)
    final = RandomForestRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.8, n_jobs=-1, random_state=random_state).fit(X, y)
    return final, metrics, features

def predict_test_engines(model, test, actual_rul, window=20):
    features = make_features(test, window)
    ends = terminal_rows(test).loc[:, ["engine_id", "cycle"]]
    terminal = features.merge(ends, on=["engine_id", "cycle"], how="inner")
    terminal["predicted_rul"] = np.maximum(0, model.predict(terminal[FEATURE_COLS]))
    terminal["actual_rul"] = actual_rul.actual_rul.to_numpy(dtype=float)
    return terminal

def save_artifacts(model, metrics, models_dir="models", processed_dir="processed_data", window=20, subset="FD001"):
    Path(models_dir).mkdir(parents=True, exist_ok=True); Path(processed_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "window": window, "feature_columns": FEATURE_COLS, "subset": subset}, Path(models_dir)/"rul_model.joblib", compress=3)
    metrics.to_csv(Path(processed_dir)/"validation_metrics.csv", index=False)

def evaluate_predictions(predictions):
    return {"MAE": mean_absolute_error(predictions.actual_rul, predictions.predicted_rul), "RMSE": np.sqrt(mean_squared_error(predictions.actual_rul, predictions.predicted_rul))}
