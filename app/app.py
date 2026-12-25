import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "predictive_maintenance_model.pkl"

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Application heading
st.title("⚙️ Predictive Maintenance System")

st.write(
    "Machine Learning-Based Machine Failure Classification"
)

st.divider()

# Machine inputs
st.subheader("Enter Machine Operating Conditions")

machine_type = st.selectbox(
    "Machine Type",
    ["L", "M", "H"]
)

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (K)", value=300.0
    )

    speed = st.number_input(
        "Rotational Speed (rpm)", value=1500
    )

    tool_wear = st.number_input(
        "Tool Wear (min)", value=100
    )

with col2:
    process_temp = st.number_input(
        "Process Temperature (K)", value=310.0
    )

    torque = st.number_input(
        "Torque (Nm)", value=40.0
    )

st.divider()

# Prediction
if st.button("Predict Machine Failure"):

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature": air_temp,
        "Process temperature": process_temp,
        "Rotational speed": speed,
        "Torque": torque,
        "Tool wear": tool_wear
    }])

    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Machine Failure Predicted!")
        else:
            st.success("✅ No Machine Failure Predicted.")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]

            failure_index = list(model.classes_).index(1)

            failure_probability = probabilities[failure_index]

            st.metric(
                "Estimated Failure Probability",
                f"{failure_probability * 100:.2f}%"
            )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()

st.caption("Predictive Maintenance | Machine Learning Project")