import streamlit as st
import pandas as pd
import joblib

# Load trained model and selected features
model = joblib.load("thyroid_rf_model.pkl")
selected_features = joblib.load("selected_features.pkl")

st.set_page_config(
    page_title="Thyroid Disease Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Thyroid Disease Prediction")
st.subheader("Random Forest Based Classification System")

st.write(
    "Enter the patient's information and thyroid test results "
    "to predict the thyroid classification."
)

st.info("This application is an ML project demonstration, not a medical diagnosis.")

# Patient information
st.header("👤 Patient Information")

age = st.number_input(
    "Age (years)",
    min_value=1,
    max_value=120,
    value=30
)

on_thyroxine = st.selectbox(
    "Is the patient taking thyroxine medication?",
    ["No", "Yes"]
)

# Thyroid test information
st.header("🧪 Thyroid Test Results")

tsh = st.number_input("TSH", min_value=0.0, value=1.0)
t3 = st.number_input("T3", min_value=0.0, value=1.0)
tt4 = st.number_input("TT4", min_value=0.0, value=100.0)
t4u = st.number_input("T4U", min_value=0.0, value=1.0)
fti = st.number_input("FTI", min_value=0.0, value=100.0)

# Convert inputs into original dataset column order
input_values = {
    0: age,
    2: 1 if on_thyroxine == "Yes" else 0,
    16: tsh,
    17: t3,
    18: tt4,
    19: t4u,
    20: fti
}

if st.button("🔍 Predict Thyroid Condition", use_container_width=True):

    input_data = pd.DataFrame(
        [[input_values[col] for col in selected_features]],
        columns=selected_features
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted Class: {prediction[0]}")

    st.caption(
        "The predicted class is the model's output. "
        "Please refer to the dataset documentation for its clinical meaning."
    )
