import numpy as np
import pandas as pd
import joblib
import streamlit as st

# Load trained objects
model = joblib.load("logistic_model_churn.pkl")
scaler = joblib.load("scaler_churn.pkl")
encoder_label = joblib.load("lablel_encoder_churn.pkl")
one_hot_encoder = joblib.load("ohe_churn.pkl")
label_target = joblib.load("target_le_churn.pkl")

st.title("📊 Customer Churn Prediction Web App")

# Collect user input
gender = st.selectbox("Gender", ["Male", "Female"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=1)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
OnlineBackup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
TechSupport = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox("Payment Method", [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)"
])
MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=50.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=100.0)

# Prediction button
if st.button("Predict Churn"):

# Prepare dataframe from user input
    input_df = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges]
    })

    # Scale numeric features
    numeric_cols = ["MonthlyCharges", "TotalCharges", "tenure"]
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    # Label encode binary categorical features
    label_cols = [
        "gender","Partner","Dependents","PhoneService",
        "OnlineSecurity","OnlineBackup","DeviceProtection",
        "TechSupport","StreamingTV","StreamingMovies","PaperlessBilling"
    ]
    for col in label_cols:
        input_df[col] = encoder_label.fit_transform(input_df[col])

    # One-hot encode multi-category features
    ohe_cols = ["MultipleLines","InternetService","PaymentMethod"]
    ohe_features = one_hot_encoder.transform(input_df[ohe_cols])
    ohe_df = pd.DataFrame(ohe_features, columns=one_hot_encoder.get_feature_names_out(ohe_cols))

    # Final dataset banaye
    X_final = pd.concat([input_df[numeric_cols + label_cols], ohe_df], axis=1)

    # Prediction
    prediction = model.predict(X_final)[0]
    prediction_label = label_target.inverse_transform([prediction])[0]


    # Show result
    st.subheader("Prediction Result")
    st.write(f"**Customer is churn: {prediction_label}**")
