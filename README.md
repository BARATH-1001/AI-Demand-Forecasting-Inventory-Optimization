# 📦 AI Demand Forecasting & Inventory Optimization

An end-to-end machine learning application that forecasts retail product demand and helps businesses make smarter inventory and replenishment decisions.

🚀 **Live Demo:** [Retail Demand Planner](https://ai-demand-forecasting-inventory-optimization-2mhcrcksyc6wtqcby.streamlit.app/)

💻 **GitHub Repository:** [AI Demand Forecasting & Inventory Optimization](https://github.com/BARATH-1001/AI-Demand-Forecasting-Inventory-Optimization)

---

## 📌 Project Overview

Accurately forecasting product demand is essential for maintaining optimal inventory levels, reducing stockouts, and avoiding excess stock.

This project uses historical retail sales data and a LightGBM machine learning model to forecast future demand for individual stores and products.

The application transforms demand forecasts into practical inventory recommendations, helping users estimate expected sales, monitor stock levels, and plan replenishment.

## 🎯 Project Objectives

- Forecast future retail product demand.
- Analyze historical sales patterns across stores and products.
- Estimate inventory requirements during supplier lead time.
- Calculate reorder points and suggested order quantities.
- Support data-driven inventory planning through an interactive dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data processing and machine learning |
| LightGBM | Demand forecasting model |
| Pandas | Data manipulation and analysis |
| Plotly | Interactive visualizations |
| Streamlit | Interactive web application |
| SQL | Retail data analysis |
| Git & GitHub | Version control and project hosting |

## 📊 Model Performance

The model was evaluated using **4 consecutive, non-overlapping 28-day rolling validation periods**, covering 56,000 store-product-day observations.

| Evaluation Metric | Result |
|---|---:|
| Forecast accuracy estimate | **89.30%** |
| WAPE | 10.70% |
| MAE | 5.98 units |
| RMSE | 7.75 units |
| sMAPE | 12.32% |
| Seasonal naive baseline WAPE | 18.02% |
| Baseline error reduction | **40.64%** |

The model reduced weighted forecast error by approximately 40.64% compared with the 7-day seasonal naive baseline.

*Note: Forecast accuracy estimate is calculated as 100 − WAPE. It is not classification accuracy.*

## ✨ Key Features

- **Demand Forecasting:** Predict future sales for selected stores and products.
- **Inventory Planning:** Estimate expected demand during supplier delivery time.
- **Reorder Point:** Identify the stock level at which replenishment should be considered.
- **Suggested Order Quantity:** Recommend how many units to order based on forecast demand and current stock.
- **Model Performance Dashboard:** View forecast evaluation metrics and baseline comparison.
- **Actual vs. Predicted Analysis:** Compare model predictions with observed sales.
- **Business Insights:** Explore store and product demand patterns.
- **Interactive Dashboard:** Adjust store, product, forecast horizon, supplier lead time, and current inventory.
- **Downloadable Reports:** Export inventory recommendations and validation results.

## 🧠 Machine Learning Workflow

1. Load and inspect historical retail sales data.
2. Perform exploratory data analysis and visualize sales trends.
3. Prepare time-based features for demand forecasting.
4. Train a LightGBM regression model.
5. Evaluate the model using rolling time-series validation.
6. Compare performance against a seasonal naive baseline.
7. Train the final model using historical data.
8. Generate forecasts and inventory recommendations through Streamlit.

## 📁 Project Structure

```text
AI-Demand-Forecasting-Inventory-Optimization/
│
├── app.py
├── analysis.sql
├── requirements.txt
├── README.md
│
├── models/
│   ├── demand_model.joblib
│   ├── history.csv
│   └── model_info.json
│
├── reports/
│   ├── rolling_metrics.json
│   ├── rolling_validation_metrics.csv
│   ├── rolling_validation_predictions.csv
│   └── EDA reports and visualizations
│
└── src/
    ├── eda.py
    ├── forecasting.py
    └── train.py
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/BARATH-1001/AI-Demand-Forecasting-Inventory-Optimization.git
```

### 2. Navigate to the project directory

```bash
cd AI-Demand-Forecasting-Inventory-Optimization
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📈 Business Impact

This project demonstrates how machine learning can support retail operations by:

- Improving demand visibility.
- Supporting timely inventory replenishment.
- Helping reduce potential stockouts.
- Identifying products with higher or lower demand.
- Supporting more informed inventory decisions.

## 👨‍💻 Author

**Barath Kumar**

Aspiring Data Analyst | Machine Learning Enthusiast

- GitHub: [BARATH-1001](https://github.com/BARATH-1001)

---

⭐ If you find this project useful, consider giving the repository a star!
