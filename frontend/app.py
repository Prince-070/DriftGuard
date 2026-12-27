import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="DriftGuard",
    page_icon="⚡",
    layout="wide"
)

API = "https://driftguard-n0rh.onrender.com"

# Get data from FastAPI
@st.cache_data(ttl=60)
def get_data(endpoint):

    response = requests.get(
        f"{API}/{endpoint}",
        timeout=120
    )

    response.raise_for_status()

    return response.json()


# Sidebar
st.sidebar.title("⚡ DriftGuard")

st.sidebar.caption(
    "Electricity Demand Forecasting & Monitoring"
)

strategy = st.sidebar.selectbox(
    "Select monitoring strategy",
    ["adaptive", "periodic"],
    format_func=lambda x: x.capitalize()
)

# Main heading
st.title("⚡ DriftGuard")
st.subheader(
    "Drift-Aware Electricity Demand Forecasting"
)

# Load backend data
try:

    comparison = pd.DataFrame(
        get_data("comparison")
    )

    history = pd.DataFrame(
        get_data(f"history/{strategy}")
    )

    retraining = pd.DataFrame(
        get_data(f"retraining/{strategy}")
    )

except requests.RequestException:

    st.error(
        "Backend is unavailable. Start FastAPI first."
    )

    st.stop()


# Convert timestamp
history["Datetime"] = pd.to_datetime(
    history["Datetime"]
)

history["Absolute_Error"] = (
    history["actual"] - history["predicted"]
).abs()

model_name = {
    "adaptive": "DriftGuard XGBoost",
    "periodic": "Periodic XGBoost"
}[strategy]

selected = comparison[
    comparison["Model"] == model_name
].iloc[0]


# Performance cards
st.markdown("### Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "MAE",
    f"{selected['MAE']:.2f} MW"
)

col2.metric(
    "RMSE",
    f"{selected['RMSE']:.2f} MW"
)

col3.metric(
    "R² Score",
    f"{selected['R2']:.5f}"
)

col4.metric(
    "Retraining Events",
    len(retraining)
)


# Actual vs predicted chart
st.markdown("### Electricity Demand Forecasting")

days = st.slider(
    "Historical window (days)",
    min_value=1,
    max_value=365,
    value=7
)

start_date = history["Datetime"].max() - pd.Timedelta(
    days=days
)

recent = history[
    history["Datetime"] >= start_date
]

fig = px.line(
    recent,
    x="Datetime",
    y=["actual", "predicted"],
    labels={
        "value": "Electricity Demand (MW)",
        "variable": "Series"
    },
    color_discrete_sequence=[
        "#2563EB", "#10B981"
    ]
)

st.plotly_chart(fig, use_container_width=True)


# Model comparison
st.markdown("### Model Comparison")

fig2 = px.bar(
    comparison,
    x="Model",
    y=["MAE", "RMSE"],
    barmode="group",
    color_discrete_sequence=[
        "#2563EB", "#F59E0B"
    ]
)

st.plotly_chart(fig2, use_container_width=True)

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)


# Performance monitoring
st.markdown("### Model Performance Monitoring")

history["Rolling_MAE"] = (
    history["Absolute_Error"]
    .rolling(168)
    .mean()
)

fig3 = px.line(
    history,
    x="Datetime",
    y="Rolling_MAE",
    color_discrete_sequence=["#F59E0B"]
)

for date in retraining["retraining_date"]:

    fig3.add_vline(
        x=pd.Timestamp(date).to_pydatetime(),
        line_color="red",
        line_dash="dash"
    )

st.plotly_chart(fig3, use_container_width=True)


# Retraining history
st.markdown("### Model Retraining History")

st.dataframe(
    retraining,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Historical replay: January 2016 – August 2018"
)

st.divider()

st.caption(
    "Developed by Prince Kumar | IIT Patna"
)
import numpy as np

st.divider()

st.header("⚡ Electricity Demand Prediction")

prediction_model = st.selectbox(
    "Select prediction model",
    ["static", "periodic", "adaptive"]
)

source = st.radio(
    "Historical data source",
    ["Use sample historical data", "Upload CSV"]
)

input_history = None

if source == "Use sample historical data":

    input_history = history[
        ["Datetime", "actual"]
    ].tail(168).rename(
        columns={"actual": "PJME_MW"}
    )

else:

    uploaded_file = st.file_uploader(
        "Upload at least 168 hourly demand observations",
        type=["csv"]
    )

    if uploaded_file is not None:

        input_history = pd.read_csv(uploaded_file)

# Prediction button
if st.button("Predict Electricity Demand"):

    if input_history is None:

        st.warning("Please upload historical data.")

    elif not {"Datetime", "PJME_MW"}.issubset(
        input_history.columns
    ):

        st.error("CSV must contain Datetime and PJME_MW.")

    else:

        data = input_history.copy()

        data["Datetime"] = pd.to_datetime(
            data["Datetime"], errors="coerce"
        )

        data["PJME_MW"] = pd.to_numeric(
            data["PJME_MW"], errors="coerce"
        )

        data = data.sort_values("Datetime").tail(168)

        expected = pd.date_range(
            end=data["Datetime"].max(),
            periods=168,
            freq="h"
        ) if data["Datetime"].notna().any() else None

        valid = (
            len(data) == 168
            and data["Datetime"].notna().all()
            and np.isfinite(data["PJME_MW"]).all()
            and (data["PJME_MW"] > 0).all()
            and pd.DatetimeIndex(
                data["Datetime"]
            ).equals(expected)
        )

        if not valid:

            st.error(
                "Provide 168 consecutive hourly records "
                "with valid demand values."
            )

        else:

            load = data["PJME_MW"]

            next_hour = (
                data["Datetime"].iloc[-1]
                + pd.Timedelta(hours=1)
            )

            payload = {
                "strategy": prediction_model,

                "features": {
                    "hour": next_hour.hour,
                    "day": next_hour.day,
                    "month": next_hour.month,
                    "dayofweek": next_hour.dayofweek,
                    "is_weekend": int(
                        next_hour.dayofweek >= 5
                    ),

                    "hour_sin": float(np.sin(
                        2 * np.pi * next_hour.hour / 24
                    )),

                    "hour_cos": float(np.cos(
                        2 * np.pi * next_hour.hour / 24
                    )),

                    "lag_1": float(load.iloc[-1]),
                    "lag_24": float(load.iloc[-24]),
                    "lag_168": float(load.iloc[-168]),

                    "rolling_mean_24": float(
                        load.tail(24).mean()
                    ),

                    "rolling_std_24": float(
                        load.tail(24).std()
                    ),

                    "rolling_mean_168": float(
                        load.mean()
                    )
                }
            }

            try:

                response = requests.post(
                    f"{API}/predict",
                    json=payload,
                    timeout=30
                )

                response.raise_for_status()

                result = response.json()

                st.success("Prediction successful!")

                st.metric(
                    "Predicted Electricity Demand",
                    f"{result['predicted_demand_MW']:,.2f} MW"
                )

                st.write("Forecast timestamp:", next_hour)
                st.write("Prediction model:", prediction_model)

            except requests.RequestException as error:

                st.error(f"Prediction failed: {error}")
        st.divider()

st.header("🔴 Simulated Real-Time Drift Monitoring")

st.caption(
    "Replay historical prediction errors using "
    "PELT and ADWIN."
)

total_days = history[
    "Datetime"
].dt.normalize().nunique()

replay_days = st.slider(
    "Historical replay duration",
    min_value=60,
    max_value=total_days,
    value=120
)

try:

    monitor_data = get_data(
        f"monitor/{strategy}?days={replay_days}"
    )

    observations = pd.DataFrame(
        monitor_data["observations"]
    )

    alerts = pd.DataFrame(
        monitor_data["alerts"]
    )

    observations["date"] = pd.to_datetime(
        observations["date"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Latest Daily MAE",
        f"{monitor_data['latest_mae']:.2f} MW"
    )

    col2.metric(
        "Total Drift Alerts",
        len(alerts)
    )

    col3.metric(
        "Replay Days",
        replay_days
    )

    fig4 = px.line(
        observations,
        x="date",
        y="MAE",
        title="Rolling Drift Detection",
        color_discrete_sequence=["#38BDF8"]
    )

    if not alerts.empty:

        for _, alert in alerts.iterrows():

            color = (
                "red"
                if alert["algorithm"] == "PELT"
                else "green"
            )

            fig4.add_vline(
                x=pd.Timestamp(
                    alert["date"]
                ).to_pydatetime(),
                line_color=color,
                line_dash="dash"
            )

        st.warning(
            f"{len(alerts)} historical drift alerts detected."
        )

    else:

        st.info("No drift alerts detected during this window.")

    st.plotly_chart(
        fig4,
        use_container_width=True
    )

    st.caption("Red lines: PELT | Green lines: ADWIN")

    st.subheader("Drift Alert History")

    if not alerts.empty:

        st.dataframe(
            alerts,
            use_container_width=True,
            hide_index=True
        )

except requests.RequestException as error:

    st.error(f"Backend connection error: {error}")

    st.stop()