"""Everything the dashboard reads, built in one place.

The notebook (notebooks/house_price.ipynb) calls :func:`build_artifacts`; the
Streamlit dashboard only reads the files it writes to ``artifacts/``:

    model.joblib          best model, refit on all rows
    metrics.json          scores of every model + dataset summary
    sales.csv.gz          cleaned sales with engineered features (for charts and the map)
    test_predictions.csv  held-out test rows: true price, predicted price, error
    importance.csv        permutation importance of the best model on the test split
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from .features import FEATURES, add_features, clean
from .train import candidates

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"

SALE_COLUMNS = ["price", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
                "view", "condition", "grade", "yr_built", "yr_renovated", "zipcode", "lat", "long",
                "sale_year", "sale_month", "house_age", "dist_to_downtown_km", "has_basement"]


def _ym(v) -> str:
    return f"{int(v) // 100}-{int(v) % 100:02d}"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data and add the engineered features."""
    out = add_features(clean(df))
    if "zipcode" not in out:
        out["zipcode"] = 0
    out["zipcode"] = pd.to_numeric(out["zipcode"], errors="coerce").fillna(0).astype(int)
    return out


def compare_models(df: pd.DataFrame, folds: int = 5, seed: int = 42, n_estimators: int | None = None):
    """Cross-validate every candidate on 80% of the rows and score it on the other 20%.

    Returns (results, fitted models, X_test, y_test) so the notebook can plot them.
    """
    X, y = df[FEATURES], np.log1p(df["price"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    cv = KFold(folds, shuffle=True, random_state=seed)
    results, fitted = {}, {}
    for name, model in candidates(seed).items():
        if n_estimators and hasattr(model, "n_estimators"):
            model.set_params(n_estimators=n_estimators)
        cv_r2 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="r2")
        model.fit(X_tr, y_tr)
        pred, true = np.expm1(model.predict(X_te)), np.expm1(y_te)
        results[name] = {
            "cv_r2_log_price": round(float(cv_r2.mean()), 4),
            "cv_r2_std": round(float(cv_r2.std()), 4),
            "test_r2_price": round(float(r2_score(true, pred)), 4),
            "test_mae_usd": round(float(mean_absolute_error(true, pred))),
            "test_mape_pct": round(100 * float(mean_absolute_percentage_error(true, pred)), 2),
        }
        fitted[name] = model
    return results, fitted, X_te, y_te


def build_artifacts(raw: pd.DataFrame, out_dir: Path = ARTIFACTS, folds: int = 5, seed: int = 42,
                    n_estimators: int | None = None) -> dict:
    """Train, compare and save everything the dashboard needs. Returns the metrics dict."""
    df = prepare(raw)
    results, fitted, X_te, y_te = compare_models(df, folds, seed, n_estimators)
    best = max(results, key=lambda k: results[k]["cv_r2_log_price"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Held-out predictions of the best model (it never saw these rows).
    test = df.loc[X_te.index, ["price", "lat", "long", "zipcode", "grade", "sqft_living"]].copy()
    test["predicted"] = np.expm1(fitted[best].predict(X_te)).round()
    test["error"] = test["predicted"] - test["price"]
    test["abs_pct_error"] = (test["error"].abs() / test["price"] * 100).round(2)
    test.to_csv(out_dir / "test_predictions.csv", index=False)

    imp = permutation_importance(fitted[best], X_te, y_te, n_repeats=5, random_state=seed, n_jobs=-1)
    (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean, "std": imp.importances_std})
     .sort_values("importance", ascending=False).to_csv(out_dir / "importance.csv", index=False))

    # Final model: the winner refit on every row.
    final = candidates(seed)[best]
    if n_estimators and hasattr(final, "n_estimators"):
        final.set_params(n_estimators=n_estimators)
    final.fit(df[FEATURES], np.log1p(df["price"]))
    joblib.dump({"model": final, "features": FEATURES}, out_dir / "model.joblib", compress=3)

    df[[c for c in SALE_COLUMNS if c in df]].to_csv(out_dir / "sales.csv.gz", index=False)
    ym = df["sale_year"] * 100 + df["sale_month"]
    metrics = {
        "best": best,
        "rows": int(len(df)),
        "features": len(FEATURES),
        "median_price": float(df["price"].median()),
        "first_sale": _ym(ym.min()),
        "last_sale": _ym(ym.max()),
        "models": results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
