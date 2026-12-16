import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("thyroid_rf_model.pkl")
selected_features = joblib.load("selected_features.pkl")

# Page configuration
st.set_page_config(
    page_title="Thyroid Disease Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Thyroid Disease Prediction")
st.write("Random Forest Based Classification System")

st.info("Enter the patient's feature values below.")

input_values = {}

for feature in selected_features:
    input_values[feature] = st.number_input(
        f"Feature {feature}",
        value=0.0
    )

if st.button("Predict"):

    input_data = pd.DataFrame(
        [input_values],
        columns=selected_features
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted Class: {prediction[0]}")
