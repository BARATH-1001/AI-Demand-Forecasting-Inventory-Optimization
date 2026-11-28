-- Run after loading train.csv into a SQL table named sales.
-- Example in SQLite: .mode csv then .import data/raw/train.csv sales

-- 1. Overall business KPIs
SELECT COUNT(*) AS records,
       COUNT(DISTINCT store) AS stores,
       COUNT(DISTINCT item) AS products,
       SUM(sales) AS total_units_sold,
       AVG(sales) AS avg_units_per_store_item_day
FROM sales;

-- 2. Monthly demand trend
SELECT strftime('%Y-%m', date) AS month,
       SUM(sales) AS units_sold
FROM sales
GROUP BY month
ORDER BY month;

-- 3. Top 10 products by total demand
SELECT item, SUM(sales) AS total_units
FROM sales
GROUP BY item
ORDER BY total_units DESC
LIMIT 10;

-- 4. Store performance
SELECT store, SUM(sales) AS total_units,
       AVG(sales) AS avg_units_per_record
FROM sales
GROUP BY store
ORDER BY total_units DESC;

-- 5. Weekday demand pattern
SELECT strftime('%w', date) AS weekday_number,
       AVG(sales) AS average_units
FROM sales
GROUP BY weekday_number
ORDER BY weekday_number;

-- 6. Store-item pairs with highest average daily demand
SELECT store, item, AVG(sales) AS avg_daily_units,
       SUM(sales) AS total_units
FROM sales
GROUP BY store, item
ORDER BY avg_daily_units DESC
LIMIT 20;
