"""Train a global LightGBM demand forecasting model with rolling validation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error
from forecasting import load_sales, add_features, feature_columns, recursive_forecast

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "train.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def wape(y_true, y_pred):
    denominator = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denominator * 100) if denominator else float("nan")


def smape(y_true, y_pred):
    denominator = np.abs(y_true) + np.abs(y_pred)
    values = np.divide(
        2 * np.abs(y_true - y_pred),
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
    return float(np.mean(values) * 100)


def make_model(n_estimators=2500):
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )


def seasonal_naive_forecast(train_raw, start_date, horizon):
    """Repeat the last 7 observed days for the requested forecast horizon."""
    last_week_start = start_date - pd.Timedelta(days=7)
    last_week = train_raw[
        train_raw.date >= last_week_start
    ][["date", "store", "item", "sales"]].copy()

    parts = []
    for step in range(horizon):
        target_date = start_date + pd.Timedelta(days=step)
        source_date = last_week_start + pd.Timedelta(days=step % 7)
        part = last_week[last_week.date == source_date][["store", "item", "sales"]].copy()
        part["date"] = target_date
        part = part.rename(columns={"sales": "naive_7day"})
        parts.append(part)

    return pd.concat(parts, ignore_index=True)


def fit_with_early_stopping(train_raw, log=False):
    """Fit on earlier dates and use the final 14 training days for early stopping."""
    train_features = add_features(train_raw).dropna(subset=feature_columns())
    X = train_features[feature_columns()]
    y = train_features["sales"]

    early_start = train_raw.date.max() - pd.Timedelta(days=13)
    fit_mask = train_features.date < early_start
    eval_mask = train_features.date >= early_start

    model = make_model()
    if fit_mask.sum() and eval_mask.sum():
        callbacks = [early_stopping(100, verbose=False)]
        if log:
            callbacks.append(log_evaluation(200))
        model.fit(
            X.loc[fit_mask],
            y.loc[fit_mask],
            eval_set=[(X.loc[eval_mask], y.loc[eval_mask])],
            callbacks=callbacks,
        )
    else:
        model.fit(X, y)

    best_iteration = int(getattr(model, "best_iteration_", 0) or model.n_estimators)
    return model, best_iteration


def evaluate_period(df, validation_start, validation_days, fold_name):
    validation_end = validation_start + pd.Timedelta(days=validation_days - 1)
    train_raw = df[df.date < validation_start].copy()
    valid_raw = df[
        (df.date >= validation_start) & (df.date <= validation_end)
    ].copy()

    if train_raw.empty or valid_raw.empty:
        raise ValueError(f"Not enough data for {fold_name}: {validation_start.date()}")

    print(f"\n{fold_name}: training through {train_raw.date.max().date()} | "
          f"validation {validation_start.date()} to {validation_end.date()}")

    model, best_iteration = fit_with_early_stopping(train_raw, log=False)
    predictions = recursive_forecast(model, train_raw, validation_start, validation_days)

    actual = valid_raw.rename(columns={"sales": "actual"})
    evaluated = predictions.merge(
        actual[["date", "store", "item", "actual"]],
        on=["date", "store", "item"],
        how="inner",
    )
    naive = seasonal_naive_forecast(train_raw, validation_start, validation_days)
    evaluated = evaluated.merge(naive, on=["date", "store", "item"], how="left")

    y_true = evaluated.actual.to_numpy(dtype=float)
    y_pred = evaluated.forecast.to_numpy(dtype=float)
    y_naive = evaluated.naive_7day.to_numpy(dtype=float)

    result = {
        "fold": fold_name,
        "validation_start": str(validation_start.date()),
        "validation_end": str(validation_end.date()),
        "rows_evaluated": int(len(evaluated)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "WAPE_percent": wape(y_true, y_pred),
        # A simple presentation score (100 - WAPE), not classification accuracy.
        "forecast_accuracy_estimate_percent": 100.0 - wape(y_true, y_pred),
        "sMAPE_percent": smape(y_true, y_pred),
        "seasonal_naive_WAPE_percent": wape(y_true, y_naive),
        "baseline_error_reduction_percent": (
            (wape(y_true, y_naive) - wape(y_true, y_pred)) / wape(y_true, y_naive) * 100
            if wape(y_true, y_naive) else float("nan")
        ),
        "best_iteration": best_iteration,
    }
    evaluated["fold"] = fold_name
    return result, evaluated, best_iteration


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Download train.csv from Kaggle first."
        )

    print("Loading data...")
    df = load_sales(DATA_PATH)
    print(f"Rows: {len(df):,} | Dates: {df.date.min().date()} to {df.date.max().date()}")

    # Four consecutive, non-overlapping 28-day validation windows ending on
    # the final day of the dataset. Each fold trains only on earlier dates.
    validation_days = 28
    number_of_folds = 4
    final_date = df.date.max().normalize()
    first_validation_start = final_date - pd.Timedelta(
        days=validation_days * number_of_folds - 1
    )

    fold_results = []
    prediction_parts = []
    best_iterations = []

    for fold_index in range(number_of_folds):
        validation_start = first_validation_start + pd.Timedelta(
            days=validation_days * fold_index
        )
        result, predictions, best_iteration = evaluate_period(
            df,
            validation_start,
            validation_days,
            f"Fold {fold_index + 1}",
        )
        fold_results.append(result)
        prediction_parts.append(predictions)
        best_iterations.append(best_iteration)
        print(f"Fold WAPE: {result['WAPE_percent']:.3f}% | "
              f"Baseline WAPE: {result['seasonal_naive_WAPE_percent']:.3f}%")

    rolling_predictions = pd.concat(prediction_parts, ignore_index=True)
    y_all = rolling_predictions.actual.to_numpy(dtype=float)
    p_all = rolling_predictions.forecast.to_numpy(dtype=float)
    n_all = rolling_predictions.naive_7day.to_numpy(dtype=float)

    overall_metrics = {
        "validation_method": "4 consecutive non-overlapping 28-day rolling-origin folds",
        "validation_start": str(rolling_predictions.date.min().date()),
        "validation_end": str(rolling_predictions.date.max().date()),
        "folds": number_of_folds,
        "rows_evaluated": int(len(rolling_predictions)),
        "MAE": float(mean_absolute_error(y_all, p_all)),
        "RMSE": float(np.sqrt(mean_squared_error(y_all, p_all))),
        "WAPE_percent": wape(y_all, p_all),
        # A simple presentation score (100 - WAPE), not classification accuracy.
        "forecast_accuracy_estimate_percent": 100.0 - wape(y_all, p_all),
        "sMAPE_percent": smape(y_all, p_all),
        "seasonal_naive_WAPE_percent": wape(y_all, n_all),
        "baseline_error_reduction_percent": (
            (wape(y_all, n_all) - wape(y_all, p_all)) / wape(y_all, n_all) * 100
            if wape(y_all, n_all) else float("nan")
        ),
        "best_iteration_median": int(np.median(best_iterations)),
        "fold_metrics": fold_results,
    }

    print("\nROLLING VALIDATION SUMMARY")
    print(json.dumps(overall_metrics, indent=2))
    pd.DataFrame(fold_results).to_csv(REPORT_DIR / "rolling_validation_metrics.csv", index=False)
    rolling_predictions.to_csv(REPORT_DIR / "rolling_validation_predictions.csv", index=False)
    (REPORT_DIR / "rolling_metrics.json").write_text(
        json.dumps(overall_metrics, indent=2), encoding="utf-8"
    )

    # Train the final production model on all available data using the
    # median best iteration from the validation folds.
    print("\nTraining final model on all historical data...")
    full_features = add_features(df).dropna(subset=feature_columns())
    final_iterations = max(100, int(np.median(best_iterations)))
    final_model = make_model(n_estimators=final_iterations)
    final_model.fit(full_features[feature_columns()], full_features["sales"])

    joblib.dump(final_model, MODEL_DIR / "demand_model.joblib")
    df.to_csv(MODEL_DIR / "history.csv", index=False)
    (MODEL_DIR / "model_info.json").write_text(
        json.dumps({
            "model": "LightGBM global regressor",
            "features": feature_columns(),
            "history_end": str(df.date.max().date()),
            "validation_metrics": overall_metrics,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved final model and history to {MODEL_DIR}")
    print(f"Rolling validation reports saved to {REPORT_DIR}")


if __name__ == "__main__":
    main()
