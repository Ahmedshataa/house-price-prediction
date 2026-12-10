"""Load the King County house sales dataset (21,613 sales, May 2014 - May 2015)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OPENML_ID = 42092  # "house_sales" on OpenML, same data as the Kaggle kc_house_data.csv
CACHE = Path(__file__).resolve().parents[2] / "data" / "kc_house_data.csv"


def load(path: str | Path | None = None) -> pd.DataFrame:
    """Read a local CSV if given or cached, otherwise download it once from OpenML."""
    if path:
        return pd.read_csv(path)
    if CACHE.exists():
        return pd.read_csv(CACHE)
    from sklearn.datasets import fetch_openml

    frame = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="auto").frame
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CACHE, index=False)
    return frame
