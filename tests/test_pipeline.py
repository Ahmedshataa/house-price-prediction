import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from house_price import report  # noqa: E402
from house_price.features import ENGINEERED, FEATURES, add_features, clean  # noqa: E402


def synthetic(n=400, seed=0):
    """Small fake dataset with the real column layout, for tests only."""
    r = np.random.default_rng(seed)
    living = r.integers(600, 4000, n)
    base = living * 0.7
    df = pd.DataFrame({
        "date": ["20140601T000000"] * n,
        "bedrooms": r.integers(1, 6, n), "bathrooms": r.choice([1, 1.5, 2, 2.5, 3], n),
        "sqft_living": living, "sqft_lot": r.integers(2000, 20000, n), "floors": r.choice([1, 2], n),
        "waterfront": r.choice([0, 1], n, p=[0.95, 0.05]), "view": r.integers(0, 5, n),
        "condition": r.integers(1, 6, n), "grade": r.integers(5, 12, n),
        "sqft_above": (base).astype(int), "sqft_basement": (living - base).astype(int),
        "yr_built": r.integers(1920, 2014, n), "yr_renovated": r.choice([0, 0, 0, 2005], n),
        "lat": r.uniform(47.2, 47.7, n), "long": r.uniform(-122.4, -121.8, n),
        "sqft_living15": r.integers(800, 3500, n), "sqft_lot15": r.integers(2000, 20000, n),
    })
    df["price"] = 150 * df["sqft_living"] + 20000 * df["grade"] + r.normal(0, 20000, n)
    return df


def test_twelve_engineered_features():
    assert len(ENGINEERED) == 12
    out = add_features(synthetic(10))
    for col in FEATURES:
        assert col in out, col
    assert out[FEATURES].isna().sum().sum() == 0


def test_feature_values():
    row = synthetic(1).assign(yr_built=2000, yr_renovated=0, sqft_basement=0, lat=47.6062, long=-122.3321)
    out = add_features(row).iloc[0]
    assert out["sale_year"] == 2014 and out["sale_month"] == 6
    assert out["house_age"] == 14 and out["was_renovated"] == 0 and out["has_basement"] == 0
    assert out["dist_to_downtown_km"] < 0.01


def test_clean_drops_bad_rows():
    df = synthetic(5)
    df.loc[0, "bedrooms"] = 33
    df.loc[1, "price"] = 0
    assert len(clean(df)) == 3


def test_artifacts_for_the_dashboard(tmp_path):
    df = synthetic().assign(zipcode=98103)
    metrics = report.build_artifacts(df, tmp_path, folds=3, n_estimators=40)
    assert metrics["best"] in {"ridge", "random_forest", "gradient_boosting"}
    for name in ["model.joblib", "metrics.json", "sales.csv.gz", "test_predictions.csv", "importance.csv"]:
        assert (tmp_path / name).exists(), name
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert set(saved["models"]) == {"ridge", "random_forest", "gradient_boosting"}
    # the fake prices are nearly linear in the inputs, so every model should learn them
    assert all(m["test_r2_price"] > 0.5 for m in saved["models"].values())
    test = pd.read_csv(tmp_path / "test_predictions.csv")
    assert len(test) == round(len(df) * 0.2) and (test["predicted"] > 0).all()
    assert len(pd.read_csv(tmp_path / "importance.csv")) == len(FEATURES)


def test_notebook_is_valid():
    import nbformat

    nb = nbformat.read(Path(__file__).resolve().parents[1] / "notebooks" / "house_price.ipynb", as_version=4)
    nbformat.validate(nb)
    assert any("build_artifacts" in c.source for c in nb.cells if c.cell_type == "code")
