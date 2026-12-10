"""Interactive dashboard for the house price model.

The notebook (notebooks/house_price.ipynb) is the backend: it trains the models and
writes artifacts/. This app only reads those files. If they are missing, it runs the
notebook once to create them.
"""
import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).parent
ART = ROOT / "artifacts"
NOTEBOOK = ROOT / "notebooks" / "house_price.ipynb"
sys.path.insert(0, str(ROOT / "src"))
from house_price.features import add_features  # noqa: E402

st.set_page_config(page_title="House Price Dashboard", page_icon="🏠", layout="wide")
TERRA, SAGE = "#E0703F", "#4F7A5A"


def run_notebook() -> None:
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOK, as_version=4)
    NotebookClient(nb, timeout=1800, resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()


@st.cache_resource
def load():
    if not (ART / "metrics.json").exists():
        with st.spinner("First run: executing the notebook to download the data and train the models (a few minutes)..."):
            run_notebook()
    return (joblib.load(ART / "model.joblib"), json.loads((ART / "metrics.json").read_text()),
            pd.read_csv(ART / "sales.csv.gz"), pd.read_csv(ART / "test_predictions.csv"),
            pd.read_csv(ART / "importance.csv"))


bundle, metrics, sales, test, importance = load()
best = metrics["best"].replace("_", " ")

st.title("🏠 House Price Dashboard")
st.caption(f"King County, Washington (Seattle area) · {metrics['rows']:,} sales from {metrics['first_sale']} "
           f"to {metrics['last_sale']} · model: {best}")

# ---- filters -------------------------------------------------------------
with st.sidebar:
    st.header("Filter the sales")
    lo, hi = int(sales["price"].min()), int(sales["price"].max())
    price = st.slider("Price ($)", lo, hi, (lo, min(hi, 2_000_000)), step=10_000, format="$%d")
    grade = st.slider("Build grade", int(sales["grade"].min()), int(sales["grade"].max()),
                      (int(sales["grade"].min()), int(sales["grade"].max())))
    beds = st.multiselect("Bedrooms", sorted(sales["bedrooms"].unique()), placeholder="any")
    water = st.toggle("Waterfront only")
    zips = st.multiselect("Zip codes", sorted(sales["zipcode"].unique()), placeholder="all")

f = sales[sales["price"].between(*price) & sales["grade"].between(*grade)]
if beds:
    f = f[f["bedrooms"].isin(beds)]
if water:
    f = f[f["waterfront"] == 1]
if zips:
    f = f[f["zipcode"].isin(zips)]

overview, mapt, explore, model_tab, predict = st.tabs(["Overview", "Map", "Explore", "Model", "Predict"])

# ---- overview ------------------------------------------------------------
with overview:
    if f.empty:
        st.warning("No sales match these filters. Widen them in the sidebar.")
    else:
        k = st.columns(4)
        k[0].metric("Sales", f"{len(f):,}")
        k[1].metric("Median price", f"${f['price'].median():,.0f}")
        k[2].metric("Median $ per sqft", f"${(f['price'] / f['sqft_living']).median():,.0f}")
        k[3].metric("Median living area", f"{f['sqft_living'].median():,.0f} sqft")
        c1, c2 = st.columns(2)
        monthly = (f.assign(month=pd.to_datetime(f["sale_year"].astype(str) + "-" + f["sale_month"].astype(str) + "-01"))
                   .groupby("month")["price"].agg(["median", "count"]).reset_index())
        c1.altair_chart(alt.Chart(monthly, title="Median price by month").mark_line(point=True, color=TERRA)
                        .encode(x=alt.X("month:T", title=None), y=alt.Y("median:Q", title="median price ($)"),
                                tooltip=["month:T", alt.Tooltip("median:Q", format="$,.0f"), "count:Q"]))
        c2.altair_chart(alt.Chart(f, title="Price distribution").mark_bar(color=SAGE)
                        .encode(x=alt.X("price:Q", bin=alt.Bin(maxbins=50), title="price ($)"), y=alt.Y("count()", title="sales")))

# ---- map -----------------------------------------------------------------
with mapt:
    if not f.empty:
        m = f.sample(min(len(f), 8000), random_state=0).copy()
        q = np.clip((np.log(m["price"]) - np.log(m["price"]).quantile(.02)) / np.ptp(np.log(m["price"]).quantile([.02, .98])), 0, 1)
        m["r"], m["g"], m["b"] = (79 + q * 145).astype(int), (122 - q * 10).astype(int), (90 - q * 27).astype(int)
        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=m["lat"].mean(), longitude=m["long"].mean(), zoom=9),
            layers=[pdk.Layer("ScatterplotLayer", m, get_position="[long, lat]", get_fill_color="[r, g, b, 160]",
                              get_radius=120, pickable=True)],
            tooltip={"text": "${price}\n{bedrooms} bd · {sqft_living} sqft · grade {grade}\nzip {zipcode}"}))
        st.caption("Green = cheaper, orange = more expensive. Up to 8,000 sales shown.")

# ---- explore -------------------------------------------------------------
with explore:
    if not f.empty:
        c1, c2 = st.columns(2)
        s = f.sample(min(len(f), 5000), random_state=0)
        c1.altair_chart(alt.Chart(s, title="Price vs living area").mark_circle(size=14, opacity=.45)
                        .encode(x=alt.X("sqft_living:Q", title="living area (sqft)"), y=alt.Y("price:Q", title="price ($)"),
                                color=alt.Color("grade:O", scale=alt.Scale(scheme="viridis")),
                                tooltip=["price", "sqft_living", "grade", "bedrooms", "zipcode"]).interactive())
        c2.altair_chart(alt.Chart(f, title="Price by build grade").mark_boxplot(color=TERRA, extent="min-max")
                        .encode(x=alt.X("grade:O"), y=alt.Y("price:Q", title="price ($)")))
        z = f.groupby("zipcode")["price"].agg(["median", "count"]).query("count >= 5").sort_values("median", ascending=False).head(15).reset_index()
        st.altair_chart(alt.Chart(z, title="Most expensive zip codes (median, at least 5 sales)").mark_bar(color=SAGE)
                        .encode(y=alt.Y("zipcode:N", sort="-x"), x=alt.X("median:Q", title="median price ($)"),
                                tooltip=["zipcode", alt.Tooltip("median:Q", format="$,.0f"), "count"]))

# ---- model ---------------------------------------------------------------
with model_tab:
    table = pd.DataFrame(metrics["models"]).T.rename(columns={
        "cv_r2_log_price": "CV R² (log price)", "cv_r2_std": "CV R² std", "test_r2_price": "Test R²",
        "test_mae_usd": "Test MAE ($)", "test_mape_pct": "Test MAPE (%)"})
    st.subheader(f"Three models compared · best: {best}")
    st.dataframe(table, width="stretch")
    st.caption("Cross-validation on 80% of the sales; test scores on the other 20%, which the models never saw.")
    c1, c2 = st.columns(2)
    c1.altair_chart(alt.Chart(importance.head(12), title="What drives the price (permutation importance)").mark_bar(color=TERRA)
                    .encode(y=alt.Y("feature:N", sort="-x", title=None), x=alt.X("importance:Q")))
    t = test.sample(min(len(test), 3000), random_state=0)
    top = float(t[["price", "predicted"]].quantile(.99).max())
    line = alt.Chart(pd.DataFrame({"v": [0, top]})).mark_line(color=TERRA).encode(x="v:Q", y="v:Q")
    c2.altair_chart((alt.Chart(t, title="Test split: predicted vs actual").mark_circle(size=12, opacity=.35, color=SAGE)
                     .encode(x=alt.X("price:Q", title="actual ($)", scale=alt.Scale(domain=[0, top])),
                             y=alt.Y("predicted:Q", title="predicted ($)", scale=alt.Scale(domain=[0, top])),
                             tooltip=["price", "predicted", "abs_pct_error"])) + line)
    test["band"] = pd.qcut(test["price"], 5, labels=["cheapest 20%", "2nd", "middle", "4th", "priciest 20%"])
    band = test.groupby("band", observed=True)["abs_pct_error"].median().reset_index()
    st.altair_chart(alt.Chart(band, title="Median error by price band (%)").mark_bar(color=SAGE)
                    .encode(x=alt.X("band:N", sort=None, title=None), y=alt.Y("abs_pct_error:Q", title="median abs error (%)")))

# ---- predict -------------------------------------------------------------
with predict:
    left, right = st.columns([3, 2])
    with left:
        c1, c2, c3 = st.columns(3)
        bedrooms = c1.number_input("Bedrooms", 0, 12, 3)
        bathrooms = c2.number_input("Bathrooms", 0.0, 8.0, 2.0, step=0.25)
        floors = c3.number_input("Floors", 1.0, 3.5, 1.0, step=0.5)
        sqft_living = c1.number_input("Living area (sqft)", 300, 13000, 1900, step=50)
        sqft_basement = c2.number_input("Of which basement (sqft)", 0, 5000, 0, step=50)
        sqft_lot = c3.number_input("Lot size (sqft)", 500, 1_000_000, 7500, step=100)
        grade_in = c1.slider("Build grade (1-13)", 1, 13, 7)
        condition = c2.slider("Condition (1-5)", 1, 5, 3)
        view = c3.slider("View (0-4)", 0, 4, 0)
        yr_built = c1.number_input("Year built", 1900, 2015, 1975)
        yr_renovated = c2.number_input("Year renovated (0 = never)", 0, 2015, 0)
        waterfront = c3.checkbox("Waterfront")
        l1, l2 = st.columns(2)
        lat = l1.number_input("Latitude", 47.15, 47.78, 47.56, step=0.01, format="%.4f")
        lon = l2.number_input("Longitude", -122.52, -121.31, -122.21, step=0.01, format="%.4f")

    def house(**over):
        r = {"date": "20150101", "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
             "sqft_lot": sqft_lot, "floors": floors, "waterfront": int(waterfront), "view": view,
             "condition": condition, "grade": grade_in, "sqft_basement": sqft_basement, "yr_built": yr_built,
             "yr_renovated": yr_renovated, "lat": lat, "long": lon, "sqft_living15": sqft_living,
             "sqft_lot15": sqft_lot}
        r.update(over)
        r["sqft_above"] = max(r["sqft_living"] - r["sqft_basement"], 0)
        return r

    def predict_rows(rows):
        X = add_features(pd.DataFrame(rows))[bundle["features"]]
        return np.expm1(bundle["model"].predict(X))

    estimate = float(predict_rows([house()])[0])
    with right:
        st.metric("Estimated price (2015 dollars)", f"${estimate:,.0f}")
        mae = metrics["models"][metrics["best"]]["test_mape_pct"]
        st.caption(f"On unseen test sales this model is off by {mae}% on average.")
        st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=10)
    sizes = np.arange(600, 6001, 200)
    curve = pd.DataFrame({"sqft_living": sizes, "price": predict_rows([house(sqft_living=int(v), sqft_basement=0) for v in sizes])})
    grades = pd.DataFrame({"grade": range(4, 14), "price": predict_rows([house(grade=g) for g in range(4, 14)])})
    w1, w2 = st.columns(2)
    w1.altair_chart(alt.Chart(curve, title="What if the house were bigger or smaller?").mark_line(color=TERRA)
                    .encode(x=alt.X("sqft_living:Q", title="living area (sqft)"), y=alt.Y("price:Q", title="estimate ($)")))
    w2.altair_chart(alt.Chart(grades, title="What if the build grade changed?").mark_bar(color=SAGE)
                    .encode(x="grade:O", y=alt.Y("price:Q", title="estimate ($)")))
    near = sales.assign(d=(sales["lat"] - lat) ** 2 + (sales["long"] - lon) ** 2).nsmallest(8, "d")
    st.markdown("**Real sales closest to this location**")
    st.dataframe(near[["price", "bedrooms", "bathrooms", "sqft_living", "grade", "yr_built", "zipcode"]], width="stretch", hide_index=True)
