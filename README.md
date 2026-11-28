<<<<<<< HEAD
# Retail Demand Forecasting & Inventory Optimization

An end-to-end time-series ML project forecasting daily sales for each store-item pair and translating demand forecasts into reorder recommendations.

## Dataset
Kaggle Store Item Demand Forecasting Challenge: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data
Download `train.csv` and place it at `data/raw/train.csv`. Accept Kaggle competition rules before downloading. The dataset is a synthetic competition dataset; disclose this in your portfolio.

Expected columns: `date, store, item, sales`.

## Setup (Windows PowerShell)
```powershell
cd retail-demand-forecasting
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train, validate, and save model
```powershell
python src/train.py
```
This performs a chronological 28-day holdout, forecasts recursively, compares against a 7-day seasonal-naive baseline, saves metrics and predictions under `reports/`, and refits the final LightGBM model on all historical data.

## Launch app
```powershell
streamlit run app.py
```

## Model design
- Global LightGBM regressor across all store-item series.
- Calendar features: weekday, month, day, week number, weekend, year.
- Lag features: 1, 7, 14, 28 days.
- Rolling mean: 7 and 28 days; rolling standard deviation: 7 days. All rolling features are shifted to exclude the target day.
- Recursive multi-step forecasting: each predicted day is appended to the series to construct future lag features.
- Metrics: MAE, RMSE, WAPE, sMAPE; benchmarked against same-weekday seasonal naive.

## Inventory assumptions
The app estimates lead-time demand from the forecast and safety stock as `z × recent_daily_sales_std × sqrt(lead_time)`. Reorder point = lead-time demand + safety stock. Suggested order = max(0, reorder point − current stock). This is a simplified policy; a production system should include supplier lead-time variability, in-transit stock, minimum order quantities, shelf capacity, service-level calibration and forecast intervals.

## Important evaluation note
The validation window is the final 28 days. It is forecast recursively from the preceding history; it is not randomly split. Do not tune features or hyperparameters on the final test window repeatedly. For stronger evidence, extend this project with rolling-origin backtesting across multiple cutoffs.

## Folder structure
```text
retail-demand-forecasting/
├── app.py
├── requirements.txt
├── README.md
├── data/raw/train.csv       # download separately
├── src/forecasting.py
├── src/train.py
├── models/                  # created after training
└── reports/                 # validation outputs
```

## EDA and SQL
```powershell
python src/eda.py
```
This prints data quality summaries and creates daily, monthly and weekday charts in `reports/`.
`analysis.sql` contains example business queries. Load `train.csv` into a SQL table named `sales` (or adapt the date functions to your database) before running them.
=======
# AI-Demand-Forecasting-Inventory-Optimization
AI-powered retail demand forecasting and inventory optimization using LightGBM and Streamlit.
>>>>>>> 523c928ff26830d06eabc05e9c17c6c76ac1d470
