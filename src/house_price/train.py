"""Train three regression models, compare them, and save the best one.

Usage:
    python -m house_price.train               # downloads the data on first run
    python -m house_price.train --csv kc.csv  # or use a local copy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import data
from .features import FEATURES, add_features, clean

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def candidates(seed: int = 42) -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=seed),
    }


def run(df, out_dir: Path = MODELS_DIR, folds: int = 5, seed: int = 42) -> dict:
    df = add_features(clean(df))
    X, y = df[FEATURES], np.log1p(df["price"])  # predict log price, report in dollars
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    cv = KFold(folds, shuffle=True, random_state=seed)
    results = {}
    for name, model in candidates(seed).items():
        cv_r2 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="r2")
        model.fit(X_tr, y_tr)
        pred = np.expm1(model.predict(X_te))
        true = np.expm1(y_te)
        results[name] = {
            "cv_r2_log_price": round(float(cv_r2.mean()), 4),
            "test_r2_price": round(float(r2_score(true, pred)), 4),
            "test_mae_usd": round(float(mean_absolute_error(true, pred))),
        }
        print(f"{name:18s} {results[name]}")
    best = max(results, key=lambda k: results[k]["cv_r2_log_price"])
    final = candidates(seed)[best].fit(X, y)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES}, out_dir / "model.joblib", compress=3)
    report = {"best": best, "rows": int(len(df)), "features": len(FEATURES), "models": results}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to kc_house_data.csv (optional)")
    args = ap.parse_args()
    report = run(data.load(args.csv))
    print("best:", report["best"])


if __name__ == "__main__":
    main()
