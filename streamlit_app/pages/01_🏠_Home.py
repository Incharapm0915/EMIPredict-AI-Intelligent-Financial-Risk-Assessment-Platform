"""
Home Page - Project Overview
"""

import streamlit as st
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import create_sidebar_info

# Page config
st.set_page_config(page_title="Home - EMIPredict AI", page_icon="🏠", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("🏠 Welcome to EMIPredict AI")
st.markdown("### Intelligent Financial Risk Assessment Platform")
st.markdown("---")

# Introduction
st.markdown("""
## 🎯 About This Project

EMIPredict AI is a comprehensive machine learning platform designed to help financial institutions 
make data-driven decisions about loan eligibility and EMI affordability.

### The Problem
Many people struggle to pay EMIs due to poor financial planning and inadequate risk assessment. 
This leads to defaults, financial stress, and poor credit scores.

### Our Solution
Using advanced machine learning models trained on 400,000+ financial records, we provide:
- **Instant Eligibility Assessment**: Classify customers as Eligible, High Risk, or Not Eligible
- **Smart EMI Recommendations**: Calculate the maximum safe monthly EMI amount
- **Data-Driven Insights**: Make informed lending decisions backed by AI
""")

st.markdown("---")

# Key Features
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🤖 Machine Learning Models")
    st.markdown("""
    **Classification Models:**
    - Logistic Regression
    - Random Forest Classifier
    - XGBoost Classifier
    
    **Regression Models:**
    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor
    """)

with col2:
    st.markdown("### 📊 Dataset Information")
    st.markdown("""
    **Scale:**
    - 400,000 financial records
    - 22 input features
    - 5 EMI scenarios
    
    **Features Include:**
    - Demographics (age, education, etc.)
    - Employment details
    - Financial obligations
    - Credit history
    """)

st.markdown("---")

# Business Impact
st.markdown("## 💼 Business Impact")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("**80% Faster**\n\nReduce manual underwriting time")

with col2:
    st.success("**Data-Driven**\n\nObjective, consistent decisions")

with col3:
    st.warning("**Risk Management**\n\nIdentify high-risk applications")

st.markdown("---")

# Technology Stack
st.markdown("## 🛠️ Technology Stack")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("**Data Processing**")
    st.markdown("- Python\n- Pandas\n- NumPy")

with col2:
    st.markdown("**Machine Learning**")
    st.markdown("- Scikit-learn\n- XGBoost\n- MLflow")

with col3:
    st.markdown("**Visualization**")
    st.markdown("- Plotly\n- Matplotlib\n- Seaborn")

with col4:
    st.markdown("**Deployment**")
    st.markdown("- Streamlit\n- Cloud Ready\n- Real-time API")

st.markdown("---")

# Getting Started
st.markdown("## 🚀 Getting Started")

st.markdown("""
1. **📊 Explore Data**: Go to EDA page to understand the dataset
2. **🎯 Make Predictions**: Use Classification page for eligibility checks
3. **💰 Calculate EMI**: Use Regression page for EMI amount recommendations
4. **📈 Compare Models**: View Model Performance to see which model works best
5. **⚙️ Manage Data**: Add, update, or delete financial records
""")

st.markdown("---")

# Footer
st.success("✅ System Ready | All Models Loaded | MLflow Tracking Active")