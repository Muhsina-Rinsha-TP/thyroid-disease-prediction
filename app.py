import streamlit as st
import pandas as pd
import joblib

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Thyroid Disease Prediction",
    page_icon="🩺",
    layout="wide"
)

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

model = joblib.load("thyroid_rf_model.pkl")
selected_features = joblib.load("selected_features.pkl")

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #f7fbff;
}

/* Header */
.main-title {
    color: #123b5d;
    font-size: 36px;
    font-weight: 750;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #607d91;
    text-align: center;
    font-size: 16px;
    margin-bottom: 30px;
}

/* Section Heading */
.section-title {
    color: #176b87;
    font-size: 22px;
    font-weight: 650;
    margin-bottom: 15px;
}

/* Input Labels */
label {
    color: #123b5d !important;
    font-weight: 500 !important;
}

/* Predict Button */
div.stButton > button {
    background: linear-gradient(90deg, #087eaa, #16a6a1);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 12px 25px;
    font-weight: 600;
    width: 100%;
    font-size: 16px;
}

div.stButton > button:hover {
    background: #075b7c;
    color: white;
}

/* Result Card */
.result-card {
    background-color: #ffffff;
    border: 1px solid #d5e8f0;
    border-left: 6px solid #16a6a1;
    border-radius: 15px;
    padding: 30px;
    margin-top: 25px;
    margin-bottom: 20px;
    box-shadow: 0px 4px 18px rgba(18, 59, 93, 0.10);
    max-width: 850px;
}

/* Result Category */
.result-category {
    color: #087eaa;
    font-size: 28px;
    font-weight: 750;
    margin-bottom: 10px;
}

/* Class Number */
.class-label {
    color: #176b87;
    font-size: 17px;
    font-weight: 600;
}

/* Description */
.result-description {
    color: #526b7c;
    font-size: 16px;
    line-height: 1.6;
    margin-top: 12px;
    margin-bottom: 0;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🩺 Thyroid Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Thyroid Classification System</div>',
    unsafe_allow_html=True
)

st.divider()

# =====================================================
# PATIENT INPUT SECTION
# =====================================================

st.markdown(
    '<div class="section-title">Enter Patient Information</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=25
    )

    thyroxine = st.selectbox(
        "Currently taking thyroxine?",
        ["No", "Yes"]
    )

    tsh = st.number_input(
        "TSH Level",
        min_value=0.0,
        value=2.0,
        step=0.1,
        format="%.3f"
    )

    t3 = st.number_input(
        "T3 Level",
        min_value=0.0,
        value=2.5,
        step=0.1,
        format="%.3f"
    )

with col2:

    tt4 = st.number_input(
        "TT4 Level",
        min_value=0.0,
        value=100.0,
        step=1.0
    )

    t4u = st.number_input(
        "T4U Level",
        min_value=0.0,
        value=1.0,
        step=0.1,
        format="%.3f"
    )

    fti = st.number_input(
        "FTI Level",
        min_value=0.0,
        value=100.0,
        step=1.0
    )

st.write("")

# =====================================================
# PREDICTION
# =====================================================

if st.button("Predict Thyroid Category"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        16: tsh,
        20: fti,
        18: tt4,
        17: t3,
        19: t4u,
        0: age,
        2: 1 if thyroxine == "Yes" else 0
    }])

    # Arrange features in training order
    input_data = input_data[selected_features]

    # Predict
    prediction = int(model.predict(input_data)[0])

    # Category descriptions
    categories = {
        1: {
            "name": "Hyperthyroid",
            "description": (
                "Hyperthyroidism is a condition in which "
                "the thyroid gland produces more thyroid "
                "hormones than the body needs."
            )
        },

        2: {
            "name": "Hypothyroid",
            "description": (
                "Hypothyroidism is a condition in which "
                "the thyroid gland produces less thyroid "
                "hormone than the body needs."
            )
        },

        3: {
            "name": "Normal",
            "description": (
                "The prediction belongs to the normal "
                "thyroid category in the dataset."
            )
        }
    }

    # Display result
    if prediction in categories:

        result = categories[prediction]

        st.markdown("---")

        # Prediction Result Card
        st.markdown(
            f"""<div class="result-card">
<div class="result-category">{result['name']}</div>
<p class="class-label">Predicted Class: Class {prediction}</p>
<p class="result-description">{result['description']}</p>
</div>""",
            unsafe_allow_html=True
        )

    else:
        st.error("Unexpected prediction class returned by the model.")
