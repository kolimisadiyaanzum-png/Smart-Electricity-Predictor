
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PowerPulse AI",
    page_icon="⚡",
    layout="wide"
)

# ==================================================
# 2. LOAD MACHINE LEARNING MODEL
# ==================================================

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "electricity_model.pkl"
)

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ==================================================
# 3. SESSION STATE
# ==================================================

if "profiles" not in st.session_state:
    st.session_state.profiles = {}

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_results" not in st.session_state:
    st.session_state.latest_results = {}

# ==================================================
# 4. CUSTOM DESIGN
# ==================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #10294a);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div[data-testid="stMetric"] {
    background: #17375e;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #2878b5;
}
.stButton > button {
    background: linear-gradient(90deg, #087cf0, #00c6d7);
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# 5. HEADER
# ==================================================

st.title("⚡ PowerPulse AI")
st.subheader("Smart Household Electricity Intelligence System")

st.write(
    "Predict electricity usage, detect unusual consumption, "
    "analyze household patterns and estimate electricity bills."
)

st.divider()

# ==================================================
# 6. SIDEBAR
# ==================================================

st.sidebar.title("⚡ PowerPulse AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "House Profiles",
        "Usage Analysis",
        "Bill Estimator",
        "Prediction History",
        "About Model"
    ]
)

st.sidebar.info(
    "Machine Learning: Random Forest Regressor"
)

st.sidebar.caption(
    "Predictions are estimates, not electrical safety diagnoses."
)

# ==================================================
# 7. HELPER FUNCTIONS
# ==================================================

def calculate_limit(readings):
    return float(np.percentile(readings, 95))


def detect_anomaly(current, prediction, limit):
    current_unusual = current > limit
    prediction_unusual = prediction > limit

    if current_unusual and prediction_unusual:
        return "Unusually High Usage", "Both current and predicted usage exceed the reference limit."

    elif current_unusual:
        return "Current Usage Is Unusual", "Current usage exceeds the reference limit."

    elif prediction_unusual:
        return "Higher Usage Predicted", "Predicted next-hour usage exceeds the reference limit."

    return "Within Historical Reference", "Current and predicted usage are within the reference limit."


def get_precautions():
    return [
        "Check whether unnecessary appliances are running.",
        "Avoid connecting too many appliances to one extension board.",
        "Use appliances according to their rated capacity.",
        "Monitor electricity consumption over the next few hours.",
        "If unusual usage continues, ask a qualified electrician to inspect the electrical system."
    ]


def make_csv(data):
    return pd.DataFrame(data).to_csv(index=False).encode("utf-8")


# ==================================================
# 8. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("🏠 Household Electricity Prediction")

    existing_profiles = list(st.session_state.profiles.keys())

    profile_options = ["Add New House"] + existing_profiles

    selected_profile = st.selectbox(
        "Select Household",
        profile_options
    )

    if selected_profile == "Add New House":
        house_name = st.text_input(
            "Enter New House Name",
            placeholder="Example: House A"
        )
        default_readings = (
            "0.5, 0.6, 0.7, 0.6, 0.8, 0.9, "
            "1.0, 1.2, 1.4, 1.3, 1.1, 1.0, "
            "0.9, 0.8, 0.7, 0.9, 1.2, 1.5, "
            "1.8, 2.0, 1.9, 1.6, 1.2, 0.8"
        )
    else:
        house_name = selected_profile
        default_readings = ", ".join(
            str(x) for x in st.session_state.profiles[selected_profile]
        )

    st.caption(
        "Enter 24 hourly household readings, from oldest to newest."
    )

    with st.form("prediction_form"):

        st.subheader("1. Current Electricity Usage")

        c1, c2, c3 = st.columns(3)

        with c1:
            current_power = st.number_input(
                "Current Power (kW)",
                min_value=0.0,
                value=1.8,
                step=0.1
            )

        with c2:
            previous_hour = st.number_input(
                "Previous Hour Usage (kW)",
                min_value=0.0,
                value=2.2,
                step=0.1
            )

        with c3:
            previous_24 = st.number_input(
                "Usage 24 Hours Ago (kW)",
                min_value=0.0,
                value=0.8,
                step=0.1
            )

        st.subheader("2. Time Information")

        c4, c5, c6 = st.columns(3)

        with c4:
            hour = st.slider("Hour of Day", 0, 23, 19)

        with c5:
            day = st.slider("Day of Month", 1, 31, 15)

        with c6:
            month = st.slider("Month", 1, 12, 7)

        day_of_week = st.selectbox(
            "Day of Week (0 = Monday, 6 = Sunday)",
            list(range(7)),
            index=2
        )

        st.subheader("3. Last 24 Hours Household Data")

        readings_text = st.text_area(
            "Enter 24 hourly readings (kW), separated by commas",
            value=default_readings,
            height=120
        )

        submitted = st.form_submit_button(
            "⚡ GENERATE PREDICTION"
        )

    if submitted:

        if not house_name.strip():
            st.error("Please enter a house name.")

        else:
            try:
                readings = [
                    float(x.strip())
                    for x in readings_text.replace("\n", ",").split(",")
                    if x.strip()
                ]

                if len(readings) != 24:
                    st.error("Please enter exactly 24 hourly readings.")

                elif any(not np.isfinite(x) or x < 0 for x in readings):
                    st.error("Readings must be valid, non-negative numbers.")

                else:
                    # Save household data
                    st.session_state.profiles[house_name] = readings

                    # Calculate individual household reference limit
                    usage_limit = calculate_limit(readings)

                    # Prepare ML input
                    input_data = pd.DataFrame(
                        [[
                            current_power,
                            hour,
                            day,
                            month,
                            day_of_week,
                            previous_hour,
                            previous_24
                        ]],
                        columns=[
                            "Power",
                            "Hour",
                            "Day",
                            "Month",
                            "DayOfWeek",
                            "Previous_Hour",
                            "Previous_24_Hours"
                        ]
                    )

                    # Predict next-hour usage
                    prediction = max(
                        0,
                        float(model.predict(input_data)[0])
                    )

                    # Detect unusual usage
                    status, explanation = detect_anomaly(
                        current_power,
                        prediction,
                        usage_limit
                    )

                    result = {
                        "House": house_name,
                        "Prediction": prediction,
                        "Limit": usage_limit,
                        "Current": current_power,
                        "Status": status,
                        "Explanation": explanation,
                        "Readings": readings,
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }

                    st.session_state.latest_results[house_name] = result

                    st.session_state.history.append({
                        "Time": result["Time"],
                        "House": house_name,
                        "Current Usage (kW)": current_power,
                        "Predicted Usage (kW)": round(prediction, 3),
                        "Reference Limit (kW)": round(usage_limit, 3),
                        "Status": status
                    })

                    st.success("Prediction generated successfully!")

            except ValueError:
                st.error("Invalid data. Please enter numbers only.")

    # DISPLAY RESULTS

    if house_name in st.session_state.latest_results:

        result = st.session_state.latest_results[house_name]

        prediction = result["Prediction"]
        limit = result["Limit"]

        st.divider()
        st.header(f"📊 Results: {house_name}")

        a, b, c = st.columns(3)

        a.metric(
            "Predicted Next-Hour Usage",
            f"{prediction:.2f} kW"
        )

        b.metric(
            "House Reference Limit",
            f"{limit:.2f} kW"
        )

        c.metric(
            "Current Usage",
            f"{result['Current']:.2f} kW"
        )

        # Gauge
        maximum = max(1, prediction * 1.2, limit * 1.2)

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prediction,
                title={"text": "Predicted Electricity Usage (kW)"},
                gauge={
                    "axis": {"range": [0, maximum]},
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "value": limit
                    }
                }
            )
        )

        fig.update_layout(
            height=320,
            paper_bgcolor="#10294a",
            font={"color": "white"}
        )

        st.plotly_chart(fig, use_container_width=True)

        # Advisory
        st.header("🔍 Smart Usage Advisory")

        if result["Status"] != "Within Historical Reference":

            st.warning("⚠️ " + result["Status"])
            st.write(result["Explanation"])

            st.subheader("Recommended Precautions")

            for precaution in get_precautions():
                st.markdown("- " + precaution)

        else:

            st.success("✅ " + result["Status"])
            st.write(result["Explanation"])

            st.markdown("""
            - Continue monitoring household usage.
            - Switch off appliances when not needed.
            - Compare usage with previous days.
            """)

        st.info(
            "This is an unusual-consumption indicator, not a fault detector. "
            "It cannot confirm damaged wiring, short circuits or overheating."
        )

        # Usage insights
        st.header("💡 Household Usage Insights")

        readings = result["Readings"]

        peak_index = int(np.argmax(readings))
        average_usage = float(np.mean(readings))

        x, y = st.columns(2)

        x.metric(
            "Average Hourly Usage",
            f"{average_usage:.2f} kW"
        )

        y.metric(
            "Highest Reading",
            f"{max(readings):.2f} kW"
        )

        st.write(
            f"Highest recorded reading is at hour {peak_index} "
            f"(0–23 hour format)."
        )

        st.line_chart(
            pd.DataFrame({
                "Hourly Usage (kW)": readings
            }),
            use_container_width=True
        )

# ==================================================
# 9. HOUSE PROFILES
# ==================================================

elif page == "House Profiles":

    st.header("🏠 Multiple House Profiles")

    if st.session_state.profiles:

        for name, readings in st.session_state.profiles.items():

            limit = calculate_limit(readings)

            with st.expander(f"🏡 {name}"):

                st.metric(
                    "Individual Reference Limit",
                    f"{limit:.2f} kW"
                )

                st.metric(
                    "Average Hourly Usage",
                    f"{np.mean(readings):.2f} kW"
                )

                st.write("24-hour readings:")

                st.write(readings)

    else:
        st.info(
            "No house profiles yet. Go to Dashboard and add a house."
        )

    st.caption(
        "Profiles are stored in the current Streamlit session. "
        "They are not permanently saved."
    )

# ==================================================
# 10. DAILY AND MONTHLY USAGE ANALYSIS
# ==================================================

elif page == "Usage Analysis":

    st.header("📈 Household Usage Analysis")

    if st.session_state.profiles:

        selected = st.selectbox(
            "Choose House",
            list(st.session_state.profiles.keys())
        )

        readings = st.session_state.profiles[selected]

        df = pd.DataFrame({
            "Hour": list(range(24)),
            "Usage (kW)": readings
        })

        st.subheader("Daily Usage Pattern")

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=df["Hour"],
                y=df["Usage (kW)"],
                name="Hourly Usage"
            )
        )

        fig.update_layout(
            xaxis_title="Hour of Day",
            yaxis_title="Usage (kW)",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Monthly Usage Estimate")

        daily_energy = sum(readings)
        monthly_energy = daily_energy * 30

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Daily Energy",
            f"{daily_energy:.2f} kWh"
        )

        c2.metric(
            "Estimated Monthly Energy",
            f"{monthly_energy:.2f} kWh"
        )

        st.caption(
            "Monthly estimate assumes this 24-hour pattern repeats "
            "every day for 30 days."
        )

    else:
        st.info("Add a household profile first.")

# ==================================================
# 11. ELECTRICITY BILL ESTIMATOR
# ==================================================

elif page == "Bill Estimator":

    st.header("💰 Electricity Bill Estimator")

    if st.session_state.profiles:

        selected = st.selectbox(
            "Choose House",
            list(st.session_state.profiles.keys())
        )

        readings = st.session_state.profiles[selected]

        tariff = st.number_input(
            "Electricity tariff (₹ per kWh)",
            min_value=0.0,
            value=7.0,
            step=0.5
        )

        daily_energy = sum(readings)
        monthly_energy = daily_energy * 30
        estimated_bill = monthly_energy * tariff

        st.subheader("Estimated Monthly Bill")

        a, b, c = st.columns(3)

        a.metric(
            "Daily Energy",
            f"{daily_energy:.2f} kWh"
        )

        b.metric(
            "Monthly Energy",
            f"{monthly_energy:.2f} kWh"
        )

        c.metric(
            "Estimated Bill",
            f"₹{estimated_bill:,.2f}"
        )

        st.info(
            "This is a simplified estimate. Actual bills may include "
            "slab rates, fixed charges, taxes and other adjustments."
        )

    else:
        st.info("Add a household profile first.")

# ==================================================
# 12. PREDICTION HISTORY AND CSV REPORT
# ==================================================

elif page == "Prediction History":

    st.header("📋 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Prediction Report (CSV)",
            data=make_csv(st.session_state.history),
            file_name="PowerPulse_AI_Report.csv",
            mime="text/csv"
        )

        st.subheader("Prediction Trend")

        st.line_chart(
            history_df.set_index("Time")[
                ["Predicted Usage (kW)", "Reference Limit (kW)"]
            ]
        )

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.session_state.latest_results = {}
            st.rerun()

    else:
        st.info("No predictions available yet.")

# ==================================================
# 13. MODEL DETAILS
# ==================================================

elif page == "About Model":

    st.header("🤖 Machine Learning Model")

    a, b, c = st.columns(3)

    a.metric("Algorithm", "Random Forest")
    b.metric("MAE", "0.3431")
    c.metric("R² Score", "0.5492")

    st.subheader("Model Information")

    st.markdown("""
    - Dataset: UCI Individual Household Electric Power Consumption
    - Training split: Chronological 80:20
    - Features: 7
    - Target: Next-hour electricity consumption
    - Prediction: Regression
    - Anomaly indicator: Household 95th-percentile reference limit
    """)

    st.subheader("How Does It Work?")

    st.markdown("""
    1. User enters household usage information.
    2. The app calculates the household's 95th-percentile limit.
    3. Random Forest predicts next-hour electricity consumption.
    4. The app compares current and predicted usage with the limit.
    5. It displays an advisory and usage insights.
    """)

    st.warning(
        "The model is trained on one household's historical dataset. "
        "Multiple profiles provide separate reference limits, but "
        "the same trained model is used for all houses. "
        "This is not a validated electrical fault detection system."
    )

# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    "⚡ PowerPulse AI | Smart Electricity Prediction & Analysis"
)
