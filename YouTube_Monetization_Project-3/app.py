import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="YouTube Monetization Modeler")

st.title("📺 YouTube Ad Revenue Prediction")
st.write("Enter video details to predict ad revenue")

# Load saved objects
model = joblib.load("lasso_ad_revenue_model.pkl")
scaler = joblib.load("scaler.pkl")
model_features = joblib.load("model_features.pkl")

# User Inputs
views = st.number_input("Views", min_value=0)
likes = st.number_input("Likes", min_value=0)
comments = st.number_input("Comments", min_value=0)
watch_time = st.number_input("Watch Time (minutes)", min_value=0.0)
video_length = st.number_input("Video Length (minutes)", min_value=0.0)
subscribers = st.number_input("Subscribers", min_value=0)

if st.button("Predict Ad Revenue"):
    input_df = pd.DataFrame({
        "views": [views],
        "likes": [likes],
        "comments": [comments],
        "watch_time_minutes": [watch_time],
        "video_length_minutes": [video_length],
        "subscribers": [subscribers]
    })

    # Add missing features as 0
    for col in model_features:
        if col not in input_df.columns:
            input_df[col] = 0

    # Ensure correct column order
    input_df = input_df[model_features]

    # Scale & predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)

    st.success(f"💰 Predicted Ad Revenue: ${prediction[0]:.2f}")

