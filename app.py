import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('fraud_model.joblib')
scaler = joblib.load('scaler.joblib')

THRESHOLD = 0.9796

st.set_page_config(page_title="Fraud Detection", page_icon="🔍", layout="centered")

st.title("🔍 Credit Card Fraud Detection")
st.markdown("Upload a CSV file to detect fraudulent transactions.")

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head())

    # Drop Class column if exists
    if 'Class' in df.columns:
        df = df.drop('Class', axis=1)

    # Scale Time and Amount
    df[['Time', 'Amount']] = scaler.transform(df[['Time', 'Amount']])

    # Predict
    probs = model.predict_proba(df)[:, 1]
    predictions = (probs >= THRESHOLD).astype(int)

    # Add results to dataframe
    df['Fraud_Probability'] = np.round(probs, 4)
    df['Prediction'] = predictions
    df['Result'] = df['Prediction'].map({0: '✅ Normal', 1: '🚨 Fraud'})

    # Summary
    total = len(df)
    fraud_count = predictions.sum()
    normal_count = total - fraud_count

    st.subheader("📊 Results Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", total)
    col2.metric("Fraud Detected", fraud_count)
    col3.metric("Normal", normal_count)

    # Results Table
    st.subheader("🔎 Detailed Results")
    st.dataframe(df[['Time', 'Amount', 'Fraud_Probability', 'Result']])

    # Download results
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name='fraud_results.csv',
        mime='text/csv'
    )