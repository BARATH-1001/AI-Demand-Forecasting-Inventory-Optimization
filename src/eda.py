"""Basic exploratory data analysis and charts for the raw Kaggle train.csv."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "train.csv"
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    df = pd.read_csv(DATA, parse_dates=["date"])
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Duplicate keys:", df.duplicated(["date", "store", "item"]).sum())
    print("Date range:", df.date.min(), "to", df.date.max())
    print("Stores:", df.store.nunique(), "Items:", df.item.nunique())
    print("Sales summary:\n", df.sales.describe())

    daily = df.groupby("date", as_index=False).sales.sum()
    plt.figure(figsize=(14, 5)); plt.plot(daily.date, daily.sales)
    plt.title("Total daily sales across stores and items"); plt.xlabel("Date"); plt.ylabel("Units sold")
    plt.tight_layout(); plt.savefig(OUT / "daily_sales.png", dpi=160); plt.close()

    df["month"] = df.date.dt.month
    monthly = df.groupby("month", as_index=False).sales.mean()
    plt.figure(figsize=(10, 4)); plt.bar(monthly.month, monthly.sales)
    plt.title("Average sales by month"); plt.xlabel("Month"); plt.ylabel("Average units per record")
    plt.tight_layout(); plt.savefig(OUT / "monthly_sales.png", dpi=160); plt.close()

    df["dow"] = df.date.dt.dayofweek
    weekday = df.groupby("dow", as_index=False).sales.mean()
    plt.figure(figsize=(10, 4)); plt.bar(weekday.dow, weekday.sales)
    plt.title("Average sales by weekday"); plt.xlabel("Weekday (Monday=0)"); plt.ylabel("Average units")
    plt.tight_layout(); plt.savefig(OUT / "weekday_sales.png", dpi=160); plt.close()

    store_item = df.groupby(["store", "item"], as_index=False).sales.mean()
    store_item.to_csv(OUT / "store_item_average_sales.csv", index=False)
    print("EDA charts saved to", OUT)

if __name__ == "__main__":
    main()
