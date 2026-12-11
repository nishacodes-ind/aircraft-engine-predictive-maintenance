"""Run the end-to-end FD001 baseline pipeline from the project root."""
import argparse
from pathlib import Path
import pandas as pd
from .preprocessing import load_cmapss, add_training_rul, add_test_rul
from .prediction import train_models, predict_test_engines, save_artifacts, evaluate_predictions
from .anomaly import fit_anomaly_detector
from .features import FEATURE_COLS, make_features

def main():
    p = argparse.ArgumentParser(); p.add_argument("--subset", default="FD001", choices=[f"FD{i:03d}" for i in range(1,5)])
    p.add_argument("--data-dir", default="dataset/raw"); p.add_argument("--window", type=int, default=20); args = p.parse_args()
    train, test, actual = load_cmapss(args.data_dir, args.subset)
    labeled, labeled_test = add_training_rul(train), add_test_rul(test, actual)
    Path("processed_data").mkdir(exist_ok=True)
    labeled.to_csv(f"processed_data/train_{args.subset}_labeled.csv", index=False); labeled_test.to_csv(f"processed_data/test_{args.subset}_labeled.csv", index=False)
    model, metrics, _ = train_models(labeled, args.window); predictions = predict_test_engines(model, test, actual, args.window)
    predictions.to_csv(f"processed_data/test_{args.subset}_predictions.csv", index=False); save_artifacts(model, metrics, window=args.window, subset=args.subset)
    metrics.to_csv(f"processed_data/validation_metrics_{args.subset}.csv", index=False)
    test_metrics = pd.DataFrame([evaluate_predictions(predictions)])
    test_metrics.to_csv(f"processed_data/test_metrics_{args.subset}.csv", index=False)
    test_metrics.to_csv("processed_data/test_metrics.csv", index=False)
    f = make_features(labeled, args.window, include_target=True); import joblib
    joblib.dump(fit_anomaly_detector(f[FEATURE_COLS]), "models/anomaly_detector.joblib")
    print("Engine-disjoint validation:\n", metrics.to_string(index=False)); print("NASA test-set evaluation:", evaluate_predictions(predictions))

if __name__ == "__main__": main()
