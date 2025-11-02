"""
Classification Prediction Page - EMI Eligibility
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import create_sidebar_info

# Page config
st.set_page_config(page_title="Classification - EMIPredict AI", page_icon="🎯", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("🎯 EMI Eligibility Prediction")
st.markdown("### Classify customers into: Eligible, High Risk, or Not Eligible")
st.markdown("---")

# Info box
st.info("💡 Enter customer financial information below to predict EMI eligibility status")

# Create input form
st.markdown("## 📝 Customer Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 👤 Personal Details")
    age = st.slider("Age", 25, 60, 35)
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married"])
    education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])
    
    st.markdown("### 🏠 Housing & Family")
    house_type = st.selectbox("House Type", ["Rented", "Own", "Family"])
    monthly_rent = st.number_input("Monthly Rent (₹)", 0, 100000, 10000, step=1000)
    family_size = st.slider("Family Size", 1, 10, 4)
    dependents = st.slider("Number of Dependents", 0, 8, 2)

with col2:
    st.markdown("### 💼 Employment Details")
    monthly_salary = st.number_input("Monthly Salary (₹)", 15000, 200000, 50000, step=5000)
    employment_type = st.selectbox("Employment Type", ["Private", "Government", "Self-employed"])
    years_of_employment = st.slider("Years of Employment", 0, 40, 5)
    
    st.markdown("### 💰 Financial Status")
    credit_score = st.slider("Credit Score", 300, 850, 650)
    bank_balance = st.number_input("Bank Balance (₹)", 0, 5000000, 100000, step=10000)
    emergency_fund = st.number_input("Emergency Fund (₹)", 0, 2000000, 50000, step=10000)
    current_emi_amount = st.number_input("Current EMI Amount (₹)", 0, 50000, 5000, step=1000)

st.markdown("---")

# Monthly expenses
st.markdown("## 💳 Monthly Expenses")

col1, col2, col3 = st.columns(3)

with col1:
    school_fees = st.number_input("School Fees (₹)", 0, 50000, 5000, step=1000)
    college_fees = st.number_input("College Fees (₹)", 0, 100000, 0, step=5000)

with col2:
    travel_expenses = st.number_input("Travel Expenses (₹)", 0, 30000, 3000, step=500)
    groceries_utilities = st.number_input("Groceries & Utilities (₹)", 0, 50000, 10000, step=1000)

with col3:
    other_monthly_expenses = st.number_input("Other Expenses (₹)", 0, 50000, 5000, step=1000)

st.markdown("---")

# Loan details
st.markdown("## 🏦 Loan Application Details")

col1, col2, col3 = st.columns(3)

with col1:
    emi_scenario = st.selectbox("EMI Scenario", [
        "E-commerce Shopping EMI",
        "Home Appliances EMI",
        "Vehicle EMI",
        "Personal Loan EMI",
        "Education EMI"
    ])

with col2:
    requested_amount = st.number_input("Requested Loan Amount (₹)", 10000, 1500000, 100000, step=10000)

with col3:
    requested_tenure = st.slider("Requested Tenure (months)", 3, 84, 12)

st.markdown("---")

# Prediction button
if st.button("🔮 Predict EMI Eligibility", type="primary", use_container_width=True):
    
    # Create input dataframe
    input_data = {
        'age': age,
        'gender': gender,
        'marital_status': marital_status,
        'education': education,
        'monthly_salary': monthly_salary,
        'employment_type': employment_type,
        'years_of_employment': years_of_employment,
        'house_type': house_type,
        'monthly_rent': monthly_rent,
        'family_size': family_size,
        'dependents': dependents,
        'school_fees': school_fees,
        'college_fees': college_fees,
        'travel_expenses': travel_expenses,
        'groceries_utilities': groceries_utilities,
        'other_monthly_expenses': other_monthly_expenses,
        'current_emi_amount': current_emi_amount,
        'credit_score': credit_score,
        'bank_balance': bank_balance,
        'emergency_fund': emergency_fund,
        'emi_scenario': emi_scenario,
        'requested_amount': requested_amount,
        'requested_tenure': requested_tenure
    }
    
    # Display summary
    st.markdown("---")
    st.markdown("## 📊 Prediction Result")
    
    with st.spinner("Analyzing financial profile..."):
        # Simple rule-based prediction for demo
        # In production, load actual trained model
        
        # Calculate financial ratios
        total_expenses = (monthly_rent + school_fees + college_fees + 
                         travel_expenses + groceries_utilities + 
                         other_monthly_expenses + current_emi_amount)
        
        disposable_income = monthly_salary - total_expenses
        expense_ratio = total_expenses / monthly_salary if monthly_salary > 0 else 1
        
        # Simple prediction logic
        if credit_score >= 700 and expense_ratio < 0.5 and disposable_income > 10000:
            prediction = "Eligible"
            color = "success"
            icon = "✅"
            message = "Customer is eligible for EMI with low risk profile"
        elif credit_score >= 600 and expense_ratio < 0.7:
            prediction = "High_Risk"
            color = "warning"
            icon = "⚠️"
            message = "Customer may be eligible but requires closer evaluation"
        else:
            prediction = "Not_Eligible"
            color = "error"
            icon = "❌"
            message = "Customer does not meet eligibility criteria"
    
    # Show result
    if color == "success":
        st.success(f"{icon} **Prediction: {prediction}**")
    elif color == "warning":
        st.warning(f"{icon} **Prediction: {prediction}**")
    else:
        st.error(f"{icon} **Prediction: {prediction}**")
    
    st.info(message)
    
    # Financial summary
    st.markdown("---")
    st.markdown("### 💡 Financial Analysis")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Monthly Salary", f"₹{monthly_salary:,.0f}")
    
    with col2:
        st.metric("Total Expenses", f"₹{total_expenses:,.0f}")
    
    with col3:
        st.metric("Disposable Income", f"₹{disposable_income:,.0f}")
    
    with col4:
        st.metric("Expense Ratio", f"{expense_ratio*100:.1f}%")
    
    # Recommendations
    st.markdown("---")
    st.markdown("### 📋 Recommendations")
    
    if prediction == "Eligible":
        st.success("""
        ✅ **Approved for Processing**
        - Low risk profile
        - Good credit score
        - Healthy financial ratios
        - Proceed with loan application
        """)
    elif prediction == "High_Risk":
        st.warning("""
        ⚠️ **Requires Further Review**
        - Consider higher interest rate
        - Request additional documentation
        - Evaluate co-borrower option
        - Recommend financial counseling
        """)
    else:
        st.error("""
        ❌ **Not Recommended**
        - High expense-to-income ratio
        - Insufficient disposable income
        - Consider smaller loan amount
        - Improve credit score first
        """)

st.markdown("---")
st.info("💡 **Note**: This is a demo prediction. In production, this would use the trained ML model.")