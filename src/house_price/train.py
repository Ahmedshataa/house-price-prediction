"""The three candidate models, and a command-line way to train without the notebook.

Usage:
    python -m house_price.train               # downloads the data on first run
    python -m house_price.train --csv kc.csv  # or use a local copy

Both this command and notebooks/house_price.ipynb write the same files to artifacts/.
"""
from __future__ import annotations

import argparse

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def candidates(seed: int = 42) -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=seed),
    }


def main() -> None:
    from . import data, report

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="path to kc_house_data.csv (optional)")
    args = ap.parse_args()
    metrics = report.build_artifacts(data.load(args.csv))
    for name, scores in metrics["models"].items():
        print(f"{name:18s} {scores}")
    print("best:", metrics["best"])


if __name__ == "__main__":
    main()
