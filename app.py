import streamlit as st
import joblib
import numpy as np

# Load model
model = joblib.load("house_price_model.joblib")

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")

st.write("Enter the house details below:")

size = st.number_input(
    "Size (sq ft)",
    min_value=100,
    value=1500
)

bedrooms = st.number_input(
    "Bedrooms",
    min_value=1,
    value=3
)

bathrooms = st.number_input(
    "Bathrooms",
    min_value=1,
    value=2
)

age = st.number_input(
    "Age of House (years)",
    min_value=0,
    value=10
)

distance = st.number_input(
    "Distance from City (km)",
    min_value=0,
    value=15
)

floor = st.number_input(
    "Floor Number",
    min_value=0,
    value=2
)

if st.button("Predict Price"):

    features = np.array([
        [
            size,
            bedrooms,
            bathrooms,
            age,
            distance,
            floor
        ]
    ])

    prediction = model.predict(features)[0]

    st.success(
        f"🏡 Estimated House Price: ₹ {prediction:,.2f}"
    )