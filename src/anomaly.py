"""Isolation Forest helper for exploratory sensor-feature outlier screening."""
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_anomaly_detector(X, contamination=0.03, random_state=42):
    if not 0 < contamination < 0.5: raise ValueError("contamination must be between 0 and 0.5")
    model = make_pipeline(StandardScaler(), IsolationForest(contamination=contamination, random_state=random_state, n_estimators=200))
    return model.fit(X)

def anomaly_labels(model, X): return model.predict(X)
