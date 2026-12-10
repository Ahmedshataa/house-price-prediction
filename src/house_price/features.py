"""Feature engineering for the King County house sales data.

The raw OpenML / Kaggle file has these columns: date, price, bedrooms,
bathrooms, sqft_living, sqft_lot, floors, waterfront, view, condition, grade,
sqft_above, sqft_basement, yr_built, yr_renovated, zipcode, lat, long,
sqft_living15, sqft_lot15.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The 12 engineered features, on top of the raw numeric columns.
ENGINEERED = [
    "sale_year",
    "sale_month",
    "house_age",
    "years_since_renovation",
    "was_renovated",
    "has_basement",
    "living_to_lot_ratio",
    "living_vs_neighbors",
    "rooms_total",
    "sqft_per_room",
    "log_sqft_living",
    "dist_to_downtown_km",
]

RAW_NUMERIC = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors", "waterfront",
    "view", "condition", "grade", "sqft_above", "sqft_basement", "yr_built",
    "lat", "long", "sqft_living15", "sqft_lot15",
]

FEATURES = RAW_NUMERIC + ENGINEERED

# Seattle downtown, used for a simple distance feature.
DOWNTOWN = (47.6062, -122.3321)


def _haversine_km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with the engineered columns added."""
    out = df.copy()
    if "date" in out:
        dates = pd.to_datetime(out["date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    else:
        dates = pd.Series(pd.NaT, index=out.index)
    out["sale_year"] = dates.dt.year.fillna(2014).astype(int)
    out["sale_month"] = dates.dt.month.fillna(6).astype(int)
    renovated = out.get("yr_renovated", pd.Series(0, index=out.index)).fillna(0)
    out["house_age"] = (out["sale_year"] - out["yr_built"]).clip(lower=0)
    last_work = np.where(renovated > 0, renovated, out["yr_built"])
    out["years_since_renovation"] = (out["sale_year"] - last_work).clip(lower=0)
    out["was_renovated"] = (renovated > 0).astype(int)
    out["has_basement"] = (out["sqft_basement"] > 0).astype(int)
    out["living_to_lot_ratio"] = out["sqft_living"] / out["sqft_lot"].clip(lower=1)
    out["living_vs_neighbors"] = out["sqft_living"] / out["sqft_living15"].clip(lower=1)
    out["rooms_total"] = out["bedrooms"] + out["bathrooms"]
    out["sqft_per_room"] = out["sqft_living"] / out["rooms_total"].clip(lower=1)
    out["log_sqft_living"] = np.log1p(out["sqft_living"])
    out["dist_to_downtown_km"] = _haversine_km(out["lat"], out["long"], *DOWNTOWN)
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that cannot be used and obvious data-entry errors."""
    df = df.dropna(subset=["price", "sqft_living", "yr_built"])
    df = df[(df["price"] > 0) & (df["sqft_living"] > 0)]
    df = df[df["bedrooms"] < 15]  # one listing has 33 bedrooms for 1,620 sqft
    return df.reset_index(drop=True)
