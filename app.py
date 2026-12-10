"""Streamlit app: enter a house's details and get a price estimate."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from house_price.features import add_features  # noqa: E402

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")


@st.cache_resource
def load_model():
    path = ROOT / "models" / "model.joblib"
    if not path.exists():
        from house_price import data, train

        with st.spinner("First run: downloading the data and training the models (about a minute)..."):
            train.run(data.load())
    return joblib.load(path)


bundle = load_model()
metrics_path = ROOT / "models" / "metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

st.title("🏠 House Price Prediction")
st.caption("King County, Washington (Seattle area). Trained on 21,613 real sales from May 2014 to May 2015.")

left, right = st.columns([3, 2])
with left:
    c1, c2, c3 = st.columns(3)
    bedrooms = c1.number_input("Bedrooms", 0, 12, 3)
    bathrooms = c2.number_input("Bathrooms", 0.0, 8.0, 2.0, step=0.25)
    floors = c3.number_input("Floors", 1.0, 3.5, 1.0, step=0.5)
    sqft_living = c1.number_input("Living area (sqft)", 300, 13000, 1900, step=50)
    sqft_basement = c2.number_input("Of which basement (sqft)", 0, 5000, 0, step=50)
    sqft_lot = c3.number_input("Lot size (sqft)", 500, 1_000_000, 7500, step=100)
    grade = c1.slider("Build quality grade (1-13)", 1, 13, 7)
    condition = c2.slider("Condition (1-5)", 1, 5, 3)
    view = c3.slider("View (0-4)", 0, 4, 0)
    yr_built = c1.number_input("Year built", 1900, 2015, 1975)
    yr_renovated = c2.number_input("Year renovated (0 = never)", 0, 2015, 0)
    waterfront = c3.checkbox("Waterfront")
    st.markdown("**Location**")
    l1, l2 = st.columns(2)
    lat = l1.number_input("Latitude", 47.15, 47.78, 47.56, step=0.01, format="%.4f")
    lon = l2.number_input("Longitude", -122.52, -121.31, -122.21, step=0.01, format="%.4f")
    sqft_living15 = l1.number_input("Avg living area of 15 nearest homes", 400, 6500, 1850, step=50)
    sqft_lot15 = l2.number_input("Avg lot of 15 nearest homes", 600, 900_000, 7600, step=100)

row = pd.DataFrame([{
    "date": "20150101", "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
    "sqft_lot": sqft_lot, "floors": floors, "waterfront": int(waterfront), "view": view,
    "condition": condition, "grade": grade, "sqft_above": max(sqft_living - sqft_basement, 0),
    "sqft_basement": sqft_basement, "yr_built": yr_built, "yr_renovated": yr_renovated,
    "lat": lat, "long": lon, "sqft_living15": sqft_living15, "sqft_lot15": sqft_lot15,
}])
import numpy as np  # noqa: E402

price = float(np.expm1(bundle["model"].predict(add_features(row)[bundle["features"]])[0]))

with right:
    st.metric("Estimated price (2015 dollars)", f"${price:,.0f}")
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=9)
    if metrics:
        st.markdown(f"**Model:** {metrics['best'].replace('_', ' ')}")
        st.dataframe(pd.DataFrame(metrics["models"]).T, width="stretch")
        st.caption("Scores measured on a 20% test split the model never saw while training.")
