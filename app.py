import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('churn_model.pkl')

st.title("Customer Churn Predictor")
st.write("Enter customer details to predict whether they'll churn.")

# --- User-friendly inputs ---
age = st.number_input("Age", min_value=18, max_value=65, value=35)
tenure = st.number_input("Tenure (months)", min_value=1, max_value=60, value=30)
usage = st.number_input("Usage Frequency", min_value=1, max_value=30, value=15)
support_calls = st.number_input("Support Calls", min_value=0, max_value=10, value=3)
payment_delay = st.number_input("Payment Delay (days)", min_value=0, max_value=30, value=13)
total_spend = st.number_input("Total Spend", min_value=100, max_value=1000, value=630)
last_interaction = st.number_input("Last Interaction (days ago)", min_value=1, max_value=30, value=14)

gender = st.selectbox("Gender", ["Female", "Male"])
subscription = st.selectbox("Subscription Type", ["Basic", "Standard", "Premium"])
contract = st.selectbox("Contract Length", ["Annual", "Monthly", "Quarterly"])

# --- Convert inputs into the 12 encoded columns the model expects ---
gender_male = 1 if gender == "Male" else 0
sub_premium = 1 if subscription == "Premium" else 0
sub_standard = 1 if subscription == "Standard" else 0
contract_monthly = 1 if contract == "Monthly" else 0
contract_quarterly = 1 if contract == "Quarterly" else 0

# Build a single-row dataframe in the EXACT column order the model was trained on
input_data = pd.DataFrame([[
    age, tenure, usage, support_calls, payment_delay, total_spend, last_interaction,
    gender_male, sub_premium, sub_standard, contract_monthly, contract_quarterly
]], columns=[
    'Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay',
    'Total Spend', 'Last Interaction', 'Gender_Male',
    'Subscription Type_Premium', 'Subscription Type_Standard',
    'Contract Length_Monthly', 'Contract Length_Quarterly'
])

# --- Predict when the button is clicked ---
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    if prediction == 1:
        st.error("⚠️ This customer is likely to CHURN.")
    else:
        st.success("✅ This customer is likely to STAY.")