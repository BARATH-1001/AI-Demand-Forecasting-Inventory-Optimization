from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.forecasting import recursive_forecast

st.set_page_config(page_title="Retail Demand Planner", page_icon="📦", layout="wide")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "demand_model.joblib"
HISTORY_PATH = ROOT / "models" / "history.csv"
INFO_PATH = ROOT / "models" / "model_info.json"
ROLLING_PREDICTIONS_PATH = ROOT / "reports" / "rolling_validation_predictions.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
  --bg: #071426;
  --surface: #0D1E35;
  --surface-raised: #132A49;
  --ink: #EAF3FF;
  --muted: #9CB5D1;
  --line: #1E3B5D;
  --accent: #2589FF;
  --accent-bright: #61B0FF;
  --teal: #61B0FF;
  --coral: #FFB86B;
}

.stApp {
  background: radial-gradient(ellipse at 80% 0%, #102E55 0%, var(--bg) 52%);
  color: var(--ink);
  font-family: 'DM Sans', sans-serif;
}
h1,h2,h3,h4 {
  color: var(--ink) !important;
  font-family: 'Manrope', sans-serif !important;
  letter-spacing: -0.025em;
}
p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: var(--ink); }

[data-testid="stSidebar"] {
  background: #061120;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: var(--ink) !important;
  opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: var(--muted) !important; }

.hero {
  background: linear-gradient(125deg, #0B1D35 0%, #123B68 58%, #1268C7 100%);
  padding: 1.5rem 1.7rem;
  border: 1px solid #24558A;
  border-radius: 22px;
  color: white;
  margin-bottom: 1.3rem;
  box-shadow: 0 14px 34px #05081370;
}
.hero h1 {
  color: #ffffff !important;
  font-size: clamp(1.55rem, 2.5vw, 2.35rem);
  margin: 0 0 .55rem;
}
.hero p { color: #D8E9FF !important; margin: 0; font-size: 1rem; }
.hero .chip {
  display: inline-block;
  margin-top: 1rem;
  padding: .4rem .8rem;
  border: 1px solid #ffffff35;
  border-radius: 999px;
  background: #ffffff0c;
  color: #E5F1FF;
  font-size: .82rem;
  font-weight: 600;
}
.kicker {
  color: var(--teal) !important;
  font-size: .75rem;
  font-weight: 800;
  letter-spacing: .12em;
  text-transform: uppercase;
  margin-bottom: .25rem;
}
.note { color: var(--muted) !important; font-size: .92rem; margin-top: -.35rem; margin-bottom: .8rem; }
.metric {
  background: linear-gradient(145deg, #102746, #0D1E35);
  border: 1px solid var(--line);
  border-top: 2px solid var(--accent);
  border-radius: 17px;
  padding: 1rem 1.05rem;
  min-height: 125px;
  box-shadow: 0 8px 24px #05081328;
}
.metric-label { color: var(--muted) !important; font-size: .83rem; font-weight: 700; margin-bottom: .5rem; }
.metric-value { color: #f2f4ff !important; font-family: 'Manrope', sans-serif; font-weight: 800; font-size: clamp(1.4rem, 2vw, 1.95rem); line-height: 1.15; }
.metric-foot { color: var(--teal) !important; font-size: .78rem; font-weight: 700; margin-top: .55rem; }
.panel {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1rem 1.2rem;
  box-shadow: 0 8px 24px #05081324;
}
.status-low { background: #302719; color: #FFD9A8 !important; border: 1px solid #68502C; border-left: 4px solid var(--coral); border-radius: 13px; padding: 1rem; font-weight: 600; }
.status-good { background: #102B42; color: #B9DEFF !important; border: 1px solid #24558A; border-left: 4px solid var(--teal); border-radius: 13px; padding: 1rem; font-weight: 600; }

div[data-testid="stMetric"] {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: .8rem 1rem;
}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p { color: var(--muted) !important; }
div[data-testid="stMetricValue"] { color: var(--ink) !important; font-family: 'Manrope', sans-serif; }

/* Consistent dark controls with readable labels */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-testid="stNumberInput"] > div {
  background: var(--surface-raised) !important;
  border-color: #2B4E73 !important;
  color: var(--ink) !important;
  border-radius: 10px !important;
}
input, [data-baseweb="select"] *, [data-testid="stNumberInput"] * {
  color: var(--ink) !important;
}
[data-baseweb="popover"], [data-baseweb="menu"] {
  background: var(--surface-raised) !important;
}
[data-baseweb="menu"] li { color: var(--ink) !important; }
.stSlider [data-baseweb="slider"] div { background-color: var(--accent) !important; }
.stProgress > div > div > div > div { background-color: var(--teal) !important; }

.stDownloadButton button {
  background: var(--accent);
  color: #ffffff;
  border: 1px solid var(--accent);
  border-radius: 11px;
  font-weight: 700;
}
.stDownloadButton button:hover { background: #1268C7; color: #ffffff; border-color: #1268C7; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 13px; overflow: hidden; }
hr { border-color: var(--line) !important; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists() or not HISTORY_PATH.exists():
    st.warning("Forecast model files are missing. Run `python src/train.py` first.")
    st.stop()

@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_history():
    return pd.read_csv(HISTORY_PATH, parse_dates=["date"])

model = get_model()
history = get_history()
info = json.loads(INFO_PATH.read_text()) if INFO_PATH.exists() else {}
metrics = info.get("validation_metrics", {})

@st.cache_data
def get_rolling_predictions():
    if ROLLING_PREDICTIONS_PATH.exists():
        return pd.read_csv(ROLLING_PREDICTIONS_PATH, parse_dates=["date"])
    return pd.DataFrame()

rolling_predictions = get_rolling_predictions()

with st.sidebar:
    st.markdown("## 📦 Forecast planner")
    st.caption("Choose a store and product to plan sales and restocking.")
    st.divider()
    store = st.selectbox("Store location", sorted(history.store.unique().tolist()))
    item = st.selectbox("Product number", sorted(history.item.unique().tolist()))
    horizon = st.slider("Days to forecast", 7, 28, 14)
    lead_time = st.slider("Supplier delivery time (days)", 1, 30, 7)
    current_stock = st.number_input("Units currently in stock", min_value=0, value=100, step=10)
    service_z = st.selectbox(
        "Backup stock preference",
        [1.28, 1.65, 1.96, 2.33],
        index=1,
        format_func=lambda z: {1.28:"Standard · 90%",1.65:"Balanced · 95%",1.96:"High · 97.5%",2.33:"Very high · 99%"}[z]
    )
    st.divider()
    st.caption("Tip: Change the stock amount to see when a new order is recommended.")

series = history[(history.store == store) & (history.item == item)].sort_values("date")
if series.empty:
    st.error("No sales history was found for this store and product.")
    st.stop()

last_date = series.date.max()
forecast = recursive_forecast(model, history, last_date + pd.Timedelta(days=1), horizon,
                              stores=[int(store)], items=[int(item)])
if forecast.empty:
    st.error("Could not generate a forecast for this store and product.")
    st.stop()

lead_forecast = forecast.head(lead_time)
expected_lead_demand = float(lead_forecast.forecast.sum())
recent = series.sales.tail(28).astype(float)
daily_std = float(recent.std(ddof=1)) if len(recent) > 1 else 0.0
safety_stock = service_z * daily_std * np.sqrt(lead_time)
reorder_point = expected_lead_demand + safety_stock
recommended_order = max(0, int(np.ceil(reorder_point - current_stock)))
total_forecast = float(forecast.forecast.sum())

st.markdown(f"""
<div class="hero">
  <h1>Retail Demand & Inventory Planner</h1>
  <p>See what may sell, check your stock, and plan your next order — in simple terms.</p>
  <span class="chip">📍 Store {int(store)} &nbsp; · &nbsp; Product {int(item)} &nbsp; · &nbsp; {horizon}-day outlook</span>
</div>
""", unsafe_allow_html=True)

# Model performance cards from the rolling-origin validation run
if metrics:
    st.markdown('<div class="kicker">Model quality</div>', unsafe_allow_html=True)
    st.subheader("Forecast performance")
    st.markdown('<div class="note">Evaluated on four separate 28-day periods (56,000 store-product-day observations).</div>', unsafe_allow_html=True)
    mcols = st.columns(4)
    model_cards = [
        ("Forecast accuracy estimate", f"{metrics.get('forecast_accuracy_estimate_percent', 0):.2f}%", "100 − WAPE; not classification accuracy"),
        ("WAPE", f"{metrics.get('WAPE_percent', 0):.2f}%", "Weighted forecast error"),
        ("MAE", f"{metrics.get('MAE', 0):.2f}", "Average absolute error · units"),
        ("Baseline error reduction", f"{metrics.get('baseline_error_reduction_percent', 0):.2f}%", "Compared with 7-day seasonal baseline"),
    ]
    for mcol, (label, value, foot) in zip(mcols, model_cards):
        with mcol:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)
    st.caption(f"Rolling validation: {metrics.get('validation_start', '—')} to {metrics.get('validation_end', '—')} · {metrics.get('rows_evaluated', 0):,} observations")

st.markdown('<div class="kicker">At a glance</div>', unsafe_allow_html=True)
st.subheader("Your stock summary")
st.markdown('<div class="note">A quick overview of expected sales and whether it may be time to restock.</div>', unsafe_allow_html=True)

cols = st.columns(4)
cards = [
    ("🛍️ Expected sales", f"{total_forecast:,.0f} units", f"Next {horizon} days"),
    ("🚚 Sales before delivery", f"{expected_lead_demand:,.1f} units", f"During {lead_time} delivery days"),
    ("🔔 Reorder when stock reaches", f"{reorder_point:,.1f} units", "Includes backup stock"),
    ("📦 Suggested order", f"{recommended_order:,} units", "Based on current stock"),
]
for col, (label, value, foot) in zip(cols, cards):
    with col:
        st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)

st.write("")
st.markdown('<div class="kicker">Sales outlook</div>', unsafe_allow_html=True)
st.subheader("Expected daily sales")
st.markdown('<div class="note">Blue shows past sales. Teal shows the model’s expected sales for upcoming days.</div>', unsafe_allow_html=True)

chart_col, insight_col = st.columns([2.3, 1], gap="large")
with chart_col:
    fig = go.Figure()
    hist_view = series.tail(60)
    fig.add_trace(go.Scatter(x=hist_view.date, y=hist_view.sales, mode="lines",
        name="Past sales", line=dict(color="#61B0FF", width=2.5),
        hovertemplate="%{x|%d %b %Y}<br>Past sales: %{y:.0f} units<extra></extra>"))
    fig.add_trace(go.Scatter(x=forecast.date, y=forecast.forecast, mode="lines+markers",
        name="Expected sales", line=dict(color="#2589FF", width=3),
        marker=dict(size=5, color="#2589FF"),
        hovertemplate="%{x|%d %b %Y}<br>Expected: %{y:.1f} units<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=8,r=8,t=20,b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0D1E35",
        font=dict(family="DM Sans, sans-serif", color="#C7DDF5", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(showgrid=False, title=None, linecolor="#294B70", tickfont=dict(color="#9CB5D1")),
        yaxis=dict(title=dict(text="Units sold", font=dict(color="#C7DDF5")), gridcolor="#1E3B5D", zeroline=False, tickfont=dict(color="#9CB5D1")),
        hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})
with insight_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### 🧠 What this means")
    average_daily = total_forecast / max(horizon, 1)
    st.metric("Average expected sales", f"{average_daily:.1f} units/day")
    st.write(f"The model expects around **{average_daily:.1f} units** to sell each day.")
    st.write(f"Your supplier may take **{lead_time} days** to deliver. Backup stock helps protect against higher-than-expected sales.")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="kicker">Stock planning</div>', unsafe_allow_html=True)
st.subheader("Should you order more?")
st.markdown('<div class="note">The reorder point is the stock level where it is sensible to place a new order.</div>', unsafe_allow_html=True)
left, right = st.columns([1.1, 1], gap="large")
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Your stock levels")
    st.metric("Units currently available", f"{current_stock:,.0f}")
    st.metric("Reorder point", f"{reorder_point:,.1f}")
    st.metric("Extra backup stock", f"{safety_stock:,.1f}")
    st.progress(min(float(current_stock / max(reorder_point, 1)), 1.0), text="Current stock vs. reorder point")
    st.caption("Backup stock is extra inventory kept in case sales rise or delivery takes longer.")
    st.markdown("</div>", unsafe_allow_html=True)
with right:
    if current_stock <= reorder_point:
        st.markdown(f'<div class="status-low">⚠️ Stock may be too low<br><br>Consider ordering <b>{recommended_order:,} units</b> to reach the estimated reorder level.</div>', unsafe_allow_html=True)
        st.write("")
        st.info(f"You are about **{max(0,reorder_point-current_stock):,.1f} units** below the reorder point.")
    else:
        st.markdown(f'<div class="status-good">✅ Stock looks sufficient for now<br><br>You have about <b>{current_stock-reorder_point:,.1f} units</b> above the reorder point.</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### In simple terms")
    st.write(f"• Expected sales while waiting: **{expected_lead_demand:,.1f} units**")
    st.write(f"• Extra backup stock: **{safety_stock:,.1f} units**")
    st.write(f"• Place an order around: **{reorder_point:,.1f} units in stock**")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="kicker">Daily breakdown</div>', unsafe_allow_html=True)
st.subheader("Expected sales by day")
st.markdown('<div class="note">See the expected sales for each date in your forecast.</div>', unsafe_allow_html=True)
display_forecast = forecast.copy()
display_forecast["date"] = pd.to_datetime(display_forecast["date"]).dt.strftime("%d %b %Y")
display_forecast["forecast"] = display_forecast["forecast"].round(1)
display_forecast = display_forecast.rename(columns={"date":"Date","store":"Store","item":"Product","forecast":"Expected sales (units)"})
st.dataframe(display_forecast, use_container_width=True, hide_index=True, height=330)
st.download_button("⬇️ Download forecast CSV", forecast.to_csv(index=False).encode("utf-8"),
    file_name=f"store_{store}_item_{item}_forecast.csv", mime="text/csv")

# Downloadable selected-item inventory recommendation
stock_status = ("LOW STOCK" if current_stock <= reorder_point else
                "POTENTIAL OVERSTOCK" if current_stock > total_forecast + safety_stock else "STOCK OK")
inventory_recommendation = pd.DataFrame([{
    "store": int(store), "item": int(item), "forecast_horizon_days": int(horizon),
    "supplier_lead_time_days": int(lead_time), "current_stock_units": float(current_stock),
    "expected_lead_demand_units": expected_lead_demand, "safety_stock_units": safety_stock,
    "reorder_point_units": reorder_point, "recommended_order_units": recommended_order,
    "forecast_horizon_demand_units": total_forecast, "inventory_status": stock_status
}])
st.download_button(
    "📦 Download inventory recommendation CSV",
    inventory_recommendation.to_csv(index=False).encode("utf-8"),
    file_name=f"store_{store}_item_{item}_inventory_recommendation.csv",
    mime="text/csv"
)

with st.expander("📊 How reliable is this forecast?"):
    if metrics:
        rows = []
        for key, value in metrics.items():
            if key == "fold_metrics" or isinstance(value, (dict, list)):
                continue
            rows.append({"Measure":key.replace("_"," "), "Value":round(value,3) if isinstance(value,(int,float)) else value})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Validation metrics were not found in model_info.json.")
    st.markdown("This model learns from historical data. Forecasts are estimates, not guarantees. Real stock decisions should also consider supplier delays, incoming orders, shelf capacity, promotions, and current business conditions.")

# Historical validation actual-versus-predicted view
if not rolling_predictions.empty and {"date", "actual", "forecast"}.issubset(rolling_predictions.columns):
    st.markdown('<div class="kicker">Validation evidence</div>', unsafe_allow_html=True)
    st.subheader("Actual vs. predicted sales")
    st.markdown('<div class="note">Aggregated across all stores and products during the rolling validation periods.</div>', unsafe_allow_html=True)
    validation_daily = rolling_predictions.groupby("date", as_index=False)[["actual", "forecast"]].sum()
    validation_fig = go.Figure()
    validation_fig.add_trace(go.Scatter(x=validation_daily.date, y=validation_daily.actual, mode="lines", name="Actual sales", line=dict(color="#61B0FF", width=2.3)))
    validation_fig.add_trace(go.Scatter(x=validation_daily.date, y=validation_daily.forecast, mode="lines", name="Predicted sales", line=dict(color="#2589FF", width=2.5, dash="dash")))
    validation_fig.update_layout(height=330, margin=dict(l=8,r=8,t=18,b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0D1E35", font=dict(family="DM Sans, sans-serif", color="#C7DDF5", size=12), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0), xaxis=dict(showgrid=False, title=None, linecolor="#294B70", tickfont=dict(color="#9CB5D1")), yaxis=dict(title=dict(text="Total units", font=dict(color="#C7DDF5")), gridcolor="#1E3B5D", zeroline=False, tickfont=dict(color="#9CB5D1")))
    st.plotly_chart(validation_fig, use_container_width=True, config={"displayModeBar":False})
    st.download_button("⬇️ Download actual vs predicted validation data", rolling_predictions.to_csv(index=False).encode("utf-8"), file_name="rolling_validation_actual_vs_predicted.csv", mime="text/csv")

# Compact data-driven business insights
st.markdown('<div class="kicker">Business insights</div>', unsafe_allow_html=True)
st.subheader("Demand leaders")
insight_a, insight_b = st.columns(2, gap="large")
store_demand = history.groupby("store", as_index=False).sales.mean().sort_values("sales", ascending=False).head(5)
item_demand = history.groupby("item", as_index=False).sales.mean().sort_values("sales", ascending=False).head(5)
with insight_a:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Top stores by average daily sales")
    store_demand = store_demand.rename(columns={"store":"Store", "sales":"Average daily sales"})
    store_demand["Average daily sales"] = store_demand["Average daily sales"].round(2)
    st.dataframe(store_demand, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)
with insight_b:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("#### Top products by average daily sales")
    item_demand = item_demand.rename(columns={"item":"Product", "sales":"Average daily sales"})
    item_demand["Average daily sales"] = item_demand["Average daily sales"].round(2)
    st.dataframe(item_demand, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.caption("Built with Python, LightGBM, Plotly and Streamlit · Demand forecasting & inventory planning")
