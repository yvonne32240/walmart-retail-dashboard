import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Walmart AI Retail Decision Lab",
    page_icon="📊",
    layout="wide"
)

# Load data
@st.cache_data
def load_data():
    data_path = (
        Path(__file__).resolve().parent
        / "data"
        / "predictions.csv"
    )

    df = pd.read_csv(
        data_path,
        parse_dates=["date"]
    )

    df["actual"] = pd.to_numeric(
        df["actual"],
        errors="coerce"
    )

    df["predicted"] = pd.to_numeric(
        df["predicted"],
        errors="coerce"
    )

    return df.dropna(
        subset=["actual", "predicted"]
    )

df = load_data()

# Header
st.title("Walmart AI Retail Decision Lab")

st.write(
    "Explore sales forecasts, compare forecasting "
    "models, and evaluate prediction accuracy."
)

st.divider()

# Sidebar
st.sidebar.header("Dashboard Controls")

store = st.sidebar.selectbox(
    "Select Store",
    sorted(df["store_id"].unique())
)

category = st.sidebar.selectbox(
    "Select Product Category",
    sorted(df["cat_id"].unique())
)

model = st.sidebar.selectbox(
    "Select Forecasting Model",
    sorted(df["model"].unique())
)

# Filter selected data
filtered = df[
    (df["store_id"] == store)
    & (df["cat_id"] == category)
    & (df["model"] == model)
].sort_values("date")

if filtered.empty:
    st.warning("No prediction data available.")
    st.stop()

# Forecasting metrics
actual = filtered["actual"].to_numpy()
predicted = filtered["predicted"].to_numpy()

mae = np.mean(np.abs(actual - predicted))

rmse = np.sqrt(
    np.mean((actual - predicted) ** 2)
)

denominator = np.sum(np.abs(actual))

wape = (
    np.sum(np.abs(actual - predicted))
    / denominator
    * 100
    if denominator > 0
    else np.nan
)

# Display metrics
st.subheader("Forecasting Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric(
    "WAPE",
    f"{wape:.2f}%" if np.isfinite(wape) else "N/A"
)

# Actual vs predicted chart
st.subheader("Actual vs. Predicted Sales")

chart_data = (
    filtered
    .set_index("date")[["actual", "predicted"]]
    .rename(
        columns={
            "actual": "Actual Sales",
            "predicted": "Predicted Sales"
        }
    )
)

st.line_chart(chart_data)

# Model comparison
st.subheader("Model Comparison")

comparison_data = df[
    (df["store_id"] == store)
    & (df["cat_id"] == category)
].copy()

comparison_data["absolute_error"] = np.abs(
    comparison_data["actual"]
    - comparison_data["predicted"]
)

comparison_data["squared_error"] = (
    comparison_data["actual"]
    - comparison_data["predicted"]
) ** 2

comparison = (
    comparison_data
    .groupby("model")
    .agg(
        MAE=("absolute_error", "mean"),
        MSE=("squared_error", "mean"),
        Total_Error=("absolute_error", "sum"),
        Total_Actual=("actual", lambda x: np.abs(x).sum())
    )
)

comparison["RMSE"] = np.sqrt(comparison["MSE"])

comparison["WAPE (%)"] = np.where(
    comparison["Total_Actual"] > 0,
    comparison["Total_Error"]
    / comparison["Total_Actual"]
    * 100,
    np.nan
)

comparison = comparison[
    ["MAE", "RMSE", "WAPE (%)"]
].sort_values("WAPE (%)")

st.dataframe(
    comparison.style.format("{:.2f}"),
    use_container_width=True
)

# Prediction details
st.subheader("Prediction Details")

st.dataframe(
    filtered,
    use_container_width=True
)

# Download predictions
st.download_button(
    label="Download Selected Predictions",
    data=filtered.to_csv(index=False),
    file_name="selected_predictions.csv",
    mime="text/csv"
)
