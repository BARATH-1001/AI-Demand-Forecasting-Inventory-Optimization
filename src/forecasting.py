"""Shared feature engineering and recursive forecasting utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)
ROLLING_WINDOWS = (7, 28)


def load_sales(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "store", "item", "sales"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.drop_duplicates(["date", "store", "item"])
    df["store"] = df["store"].astype("int16")
    df["item"] = df["item"].astype("int16")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date", "sales"])
    df["sales"] = df["sales"].clip(lower=0)
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe features. Every lag/rolling statistic uses prior sales."""
    x = df.sort_values(["store", "item", "date"]).copy()
    x["dow"] = x["date"].dt.dayofweek.astype("int8")
    x["month"] = x["date"].dt.month.astype("int8")
    x["day"] = x["date"].dt.day.astype("int8")
    x["weekofyear"] = x["date"].dt.isocalendar().week.astype("int16")
    x["is_weekend"] = (x["dow"] >= 5).astype("int8")
    x["year"] = x["date"].dt.year.astype("int16")
    grp = x.groupby(["store", "item"], sort=False)["sales"]
    for lag in LAGS:
        x[f"lag_{lag}"] = grp.shift(lag)
    for window in ROLLING_WINDOWS:
        x[f"rolling_mean_{window}"] = grp.transform(
            lambda s: s.shift(1).rolling(window, min_periods=window).mean()
        )
    x["rolling_std_7"] = grp.transform(
        lambda s: s.shift(1).rolling(7, min_periods=7).std()
    )
    return x


def feature_columns() -> list[str]:
    return [
        "store", "item", "dow", "month", "day", "weekofyear",
        "is_weekend", "year", "lag_1", "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_28", "rolling_std_7",
    ]


def recursive_forecast(model, history: pd.DataFrame, start_date: pd.Timestamp,
                       horizon: int, stores: list[int] | None = None,
                       items: list[int] | None = None) -> pd.DataFrame:
    """Forecast day-by-day and feed predictions back into history for future lags."""
    hist = history[["date", "store", "item", "sales"]].copy()
    hist["date"] = pd.to_datetime(hist["date"])
    if stores is None:
        stores = sorted(hist["store"].unique().tolist())
    if items is None:
        items = sorted(hist["item"].unique().tolist())
    last_date = hist["date"].max()
    if pd.Timestamp(start_date) <= last_date:
        raise ValueError(f"start_date must be after history end ({last_date.date()})")
    pairs = hist[["store", "item"]].drop_duplicates()
    pairs = pairs[pairs.store.isin(stores) & pairs.item.isin(items)]
    # Store series in dictionaries for fast lag access.
    series = {}
    for row in pairs.itertuples(index=False):
        s, i = int(row.store), int(row.item)
        values = hist[(hist.store == s) & (hist.item == i)].sort_values("date")["sales"].tolist()
        series[(s, i)] = list(map(float, values))
    output = []
    for step in range(horizon):
        date = pd.Timestamp(start_date) + pd.Timedelta(days=step)
        rows = []
        keys = []
        for (store, item), values in series.items():
            if len(values) < 28:
                continue
            row = {
                "store": store, "item": item,
                "dow": date.dayofweek, "month": date.month, "day": date.day,
                "weekofyear": int(date.isocalendar().week),
                "is_weekend": int(date.dayofweek >= 5), "year": date.year,
                "lag_1": values[-1], "lag_7": values[-7],
                "lag_14": values[-14], "lag_28": values[-28],
                "rolling_mean_7": float(np.mean(values[-7:])),
                "rolling_mean_28": float(np.mean(values[-28:])),
                "rolling_std_7": float(np.std(values[-7:], ddof=1)),
            }
            rows.append(row); keys.append((store, item))
        frame = pd.DataFrame(rows)
        if frame.empty:
            break
        pred = np.maximum(model.predict(frame[feature_columns()]), 0)
        for key, yhat in zip(keys, pred):
            series[key].append(float(yhat))
            output.append({"date": date, "store": key[0], "item": key[1], "forecast": float(yhat)})
    return pd.DataFrame(output)
