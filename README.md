# House Price Prediction

A machine learning notebook that predicts house prices in King County, Washington (the Seattle area), and an interactive Streamlit dashboard built on top of it. The notebook is the backend: it trains the models and writes the files the dashboard reads.


## Screenshots

Taken by the `Dashboard screenshots` workflow on the real data.

| Overview | Map |
|---|---|
| ![Overview](docs/screenshots/1-overview.png) | ![Map](docs/screenshots/2-map.png) |
| **Model comparison** | **Predict** |
| ![Model](docs/screenshots/4-model.png) | ![Predict](docs/screenshots/5-predict.png) |

## How it fits together

```
notebooks/house_price.ipynb  ──writes──▶  artifacts/  ──read by──▶  app.py (dashboard)
   EDA, features, 3 models                model.joblib, metrics.json,
   cross-validation, plots                sales, test predictions, importance
```

If `artifacts/` is missing when the dashboard starts, it runs the notebook once to create it.

## The notebook

- **Data:** the public King County house sales dataset, 21,613 sales from May 2014 to May 2015 ([OpenML 42092](https://www.openml.org/d/42092), same as the Kaggle `kc_house_data.csv`). Downloaded on the first run.
- **Exploration:** price distribution (and why the models learn log price), price vs. size and build grade, a price map, the strongest correlations.
- **12 engineered features:** sale year and month, house age, years since renovation, renovated flag, basement flag, living/lot ratio, living area vs. the 15 nearest homes, total rooms, sqft per room, log living area, and distance to downtown Seattle.
- **3 models compared:** Ridge regression, Random Forest and Gradient Boosting, each with K-fold cross-validation on 80% of the sales and a final score on the other 20%. The best is refit on every sale and saved.
- **Model checks:** permutation feature importance, predicted vs. actual on the test split, and the error distribution.

Every number in the notebook and the dashboard is computed when the notebook runs.

## The dashboard

- **Filters** in the sidebar: price range, build grade, bedrooms, waterfront, zip codes.
- **Overview:** sales count, median price, price per sqft, monthly price trend, price distribution.
- **Map:** every sale on an interactive map, coloured by price, with details on hover.
- **Explore:** price vs. living area by grade, price by grade, the most expensive zip codes.
- **Model:** the three models side by side, what drives the price, predicted vs. actual, and error by price band.
- **Predict:** enter a house and get an estimate, "what if" charts for size and grade, and the real sales closest to that location.

## Run it

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/house_price.ipynb   # or open it in Jupyter
streamlit run app.py
```

You can also skip the first step: the dashboard runs the notebook on its first start. For a quick run with fewer trees, set `FAST=1`. To use a local copy of the data, set `HOUSE_CSV=path/to/kc_house_data.csv`. Training without the notebook: `PYTHONPATH=src python -m house_price.train`.

## Tests

```bash
PYTHONPATH=src pytest -q
```

The tests use a small synthetic dataset with the real column layout. On every push, GitHub Actions runs them, executes the notebook on the real data, checks that the dashboard loads its output, and uploads the executed notebook and the model as a build artifact.

## Project layout

```
notebooks/house_price.ipynb   the analysis and training (the dashboard's backend)
src/house_price/data.py       load / cache the dataset
src/house_price/features.py   cleaning + the 12 engineered features
src/house_price/train.py      the 3 candidate models, command-line training
src/house_price/report.py     compare, score and write artifacts/
app.py                        Streamlit dashboard
tests/                        pytest suite
```
