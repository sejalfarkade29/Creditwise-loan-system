import streamlit as st
import pandas as pd

st.set_page_config(page_title="Loan Approval System", layout="centered")

st.title("💳 CreditWise Loan Approval System")

st.write("This project predicts whether a loan should be approved based on user inputs.")

# Load dataset
df = pd.read_csv("loan_approval_data.csv")

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

st.subheader("🧠 Loan Prediction")

# Example inputs (adjust based on your dataset columns)
income = st.number_input("Applicant Income", min_value=0)
loan_amount = st.number_input("Loan Amount", min_value=0)
credit_score = st.number_input("Credit Score", min_value=0)

if st.button("Predict"):
    # Dummy logic (replace with your ML model later)
    if credit_score > 600:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")
