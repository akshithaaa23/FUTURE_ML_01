import streamlit as st
import pandas as pd
import joblib

from config import MODEL_PATH

# Load model
model = joblib.load(MODEL_PATH)

# Load feature names
feature_names = joblib.load("models/features.pkl")

st.set_page_config(
    page_title="Sales Forecasting",
    page_icon="📈",
    layout="wide"
)
st.sidebar.title("About")

st.sidebar.info(
    """
    **Sales Forecasting Project**

    Developed using:
    - Python
    - Pandas
    - Scikit-learn
    - Streamlit

    Model:
    Random Forest Regressor
    """
)

st.title("📈 Sales Forecasting Dashboard")
st.markdown("Predict future sales using a Machine Learning model built with Random Forest Regression.")

year = st.selectbox(
    "Year",
    [2015, 2016, 2017, 2018]
)

month = st.selectbox(
    "Month",
    list(range(1, 13))
)

day = st.selectbox(
    "Day",
    list(range(1, 32))
)

category = st.selectbox(
    "Category",
    [
        "Furniture",
        "Office Supplies",
        "Technology"
    ]
)

region = st.selectbox(
    "Region",
    [
        "Central",
        "East",
        "South",
        "West"
    ]
)

ship_mode = st.selectbox(
    "Ship Mode",
    [
        "First Class",
        "Second Class",
        "Standard Class",
        "Same Day"
    ]
)

segment = st.selectbox(
    "Segment",
    [
        "Consumer",
        "Corporate",
        "Home Office"
    ]
)
if st.button("Predict Sales"):

    data = {}

    for feature in feature_names:
        data[feature] = 0

    data["Year"] = year
    data["Month"] = month
    data["Day"] = day

    category_feature = f"Category_{category}"
    if category_feature in data:
        data[category_feature] = 1

    region_feature = f"Region_{region}"
    if region_feature in data:
        data[region_feature] = 1

    ship_feature = f"Ship Mode_{ship_mode}"
    if ship_feature in data:
        data[ship_feature] = 1

    segment_feature = f"Segment_{segment}"
    if segment_feature in data:
        data[segment_feature] = 1

    # Create DataFrame
    input_df = pd.DataFrame([data])

    # Predict
    prediction = model.predict(input_df)

    st.metric(
    label="Predicted Sales",
    value=f"₹ {prediction[0]:,.2f}"
)
    
    