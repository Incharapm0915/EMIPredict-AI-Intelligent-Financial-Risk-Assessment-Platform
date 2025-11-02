"""
EMIPredict AI - Main Streamlit Application
"""

import streamlit as st
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

# Page configuration
st.set_page_config(
    page_title="EMIPredict AI",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .info-box {
        background-color: #f0f8ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Main page
st.markdown('<p class="main-header">💰 EMIPredict AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Intelligent Financial Risk Assessment Platform</p>', unsafe_allow_html=True)

st.markdown("---")

# Welcome section
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🎯 Classification")
    st.info("Predict EMI eligibility status: Eligible, High Risk, or Not Eligible")
    
with col2:
    st.markdown("### 💰 Regression")
    st.info("Calculate maximum safe monthly EMI amount based on financial profile")
    
with col3:
    st.markdown("### 📊 Analysis")
    st.info("Explore data patterns and model performance metrics")

st.markdown("---")

# Key Features
st.markdown("## 🚀 Key Features")

features = """
- **Dual ML Models**: Classification for eligibility and Regression for EMI amount
- **Real-time Predictions**: Instant financial risk assessment
- **MLflow Integration**: Track and compare model performance
- **Interactive EDA**: Explore 400,000+ financial records
- **Data Management**: Complete CRUD operations for financial data
"""

st.markdown(features)

# Statistics
st.markdown("---")
st.markdown("## 📈 Project Statistics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", "400,000")

with col2:
    st.metric("Input Features", "22")

with col3:
    st.metric("ML Models", "6")

with col4:
    st.metric("Target Variables", "2")

# How to use
st.markdown("---")
st.markdown("## 📖 How to Use")

st.markdown("""
1. **🏠 Home** - You are here! Overview of the platform
2. **📊 EDA** - Explore the dataset and visualize patterns
3. **🎯 Classification** - Predict EMI eligibility for a customer
4. **💰 Regression** - Calculate maximum EMI amount recommendation
5. **📈 Model Performance** - Compare ML models and view metrics
6. **⚙️ Data Management** - Manage financial records (CRUD operations)
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888;'>
    <p>Built with Streamlit • Powered by Machine Learning • MLflow Tracking</p>
    <p>EMIPredict AI - Making Loan Decisions Smarter</p>
</div>
""", unsafe_allow_html=True)