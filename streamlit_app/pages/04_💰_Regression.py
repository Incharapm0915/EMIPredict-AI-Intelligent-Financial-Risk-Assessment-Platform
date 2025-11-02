"""
Regression Prediction Page - Maximum EMI Amount
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import create_sidebar_info

# Page config
st.set_page_config(page_title="Regression - EMIPredict AI", page_icon="💰", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("💰 Maximum EMI Amount Prediction")
st.markdown("### Calculate the maximum safe monthly EMI for a customer")
st.markdown("---")

# Info box
st.info("💡 Enter customer financial information to calculate recommended maximum EMI amount")

# Create input form
st.markdown("## 📝 Customer Information")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 👤 Personal & Employment")
    age = st.slider("Age", 25, 60, 35)
    monthly_salary = st.number_input("Monthly Salary (₹)", 15000, 200000, 50000, step=5000)
    years_of_employment = st.slider("Years of Employment", 0, 40, 5)
    
    st.markdown("### 🏠 Housing")
    monthly_rent = st.number_input("Monthly Rent (₹)", 0, 100000, 10000, step=1000)
    family_size = st.slider("Family Size", 1, 10, 4)
    dependents = st.slider("Number of Dependents", 0, 8, 2)

with col2:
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

# Calculate button
if st.button("💰 Calculate Maximum EMI", type="primary", use_container_width=True):
    
    with st.spinner("Calculating optimal EMI amount..."):
        # Calculate financial metrics
        total_expenses = (monthly_rent + school_fees + college_fees + 
                         travel_expenses + groceries_utilities + 
                         other_monthly_expenses + current_emi_amount)
        
        disposable_income = monthly_salary - total_expenses
        
        # Simple calculation (40% of disposable income as safe EMI)
        # In production, use trained regression model
        safe_emi_ratio = 0.40
        
        if credit_score >= 750:
            safe_emi_ratio = 0.45
        elif credit_score < 600:
            safe_emi_ratio = 0.30
        
        max_emi = max(0, disposable_income * safe_emi_ratio)
        
        # Ensure minimum standards
        if max_emi < 500:
            max_emi = 0
    
    # Display results
    st.markdown("---")
    st.markdown("## 📊 Prediction Result")
    
    # Main prediction
    st.success(f"### 💰 Recommended Maximum EMI: ₹{max_emi:,.0f} per month")
    
    # Financial breakdown
    st.markdown("---")
    st.markdown("### 💡 Financial Breakdown")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Monthly Income", f"₹{monthly_salary:,.0f}")
        st.metric("Total Expenses", f"₹{total_expenses:,.0f}")
    
    with col2:
        st.metric("Disposable Income", f"₹{disposable_income:,.0f}")
        expense_ratio = (total_expenses / monthly_salary * 100) if monthly_salary > 0 else 0
        st.metric("Expense Ratio", f"{expense_ratio:.1f}%")
    
    with col3:
        st.metric("Credit Score", credit_score)
        st.metric("Safe EMI Ratio", f"{safe_emi_ratio*100:.0f}%")
    
    # EMI affordability analysis
    st.markdown("---")
    st.markdown("### 📈 EMI Affordability Analysis")
    
    if max_emi > 0:
        # Calculate loan amounts for different tenures
        tenures = [12, 24, 36, 48, 60]
        interest_rate = 0.12  # 12% annual interest
        
        st.markdown("**Estimated Loan Amounts** (at 12% annual interest):")
        
        cols = st.columns(len(tenures))
        for idx, tenure in enumerate(tenures):
            with cols[idx]:
                # EMI formula: P = [r*PV] / [1 - (1+r)^-n]
                # Solving for PV: PV = EMI * [1 - (1+r)^-n] / r
                monthly_rate = interest_rate / 12
                loan_amount = max_emi * (1 - (1 + monthly_rate)**(-tenure)) / monthly_rate
                st.metric(f"{tenure} months", f"₹{loan_amount:,.0f}")
    else:
        st.warning("⚠️ Current financial situation does not support additional EMI")
    
    # Recommendations
    st.markdown("---")
    st.markdown("### 📋 Recommendations")
    
    if max_emi >= 5000:
        st.success(f"""
        ✅ **Good Financial Capacity**
        - Maximum safe EMI: ₹{max_emi:,.0f}
        - Healthy disposable income
        - Can handle additional financial obligations
        - Consider loan amounts based on tenure table above
        """)
    elif max_emi > 0:
        st.warning(f"""
        ⚠️ **Limited Financial Capacity**
        - Maximum safe EMI: ₹{max_emi:,.0f}
        - Consider smaller loan amounts
        - Opt for longer tenures to reduce EMI
        - Review and reduce monthly expenses if possible
        """)
    else:
        st.error("""
        ❌ **Insufficient Financial Capacity**
        - Current expenses exceed safe limits
        - Not recommended to take additional EMI
        - Focus on reducing existing obligations
        - Build emergency fund before taking loans
        """)

st.markdown("---")
st.info("💡 **Note**: This is a demo calculation. In production, this would use the trained regression model.")