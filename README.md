# House Price Prediction

Predicts the sale price of a house in King County, Washington (the Seattle area) from its size, quality, age and location, with a Streamlit app that answers instantly.

## What it does

- **Data:** the public King County house sales dataset, 21,613 sales from May 2014 to May 2015 ([OpenML 42092](https://www.openml.org/d/42092), same as the Kaggle `kc_house_data.csv`). Downloaded automatically on first run.
- **12 engineered features** on top of the raw columns: sale year and month, house age, years since renovation, renovated flag, basement flag, living/lot ratio, living area vs. the 15 nearest homes, total rooms, sqft per room, log living area, and distance to downtown Seattle.
- **3 regression models** compared with 5-fold cross-validation: Ridge regression, Random Forest and Gradient Boosting. The model predicts log price; scores are reported in dollars on a held-out 20% test split. The best one is saved to `models/model.joblib` with its scores in `models/metrics.json`.
- **App:** enter bedrooms, area, grade, year built and location; get a price estimate, a map pin and the model comparison table.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m house_price.train   # downloads data, trains, prints the scores
streamlit run app.py
```

If you skip the training step, the app trains on its first run.

## Tests

```bash
PYTHONPATH=src pytest -q
```

The tests use a small synthetic dataset with the real column layout. GitHub Actions runs them, then trains on the real data and uploads the model and its scores.

## Project layout

```
src/house_price/data.py      load / cache the dataset
src/house_price/features.py  cleaning + the 12 engineered features
src/house_price/train.py     train, compare and save the models
app.py                       Streamlit app
tests/                       pytest suite
```
