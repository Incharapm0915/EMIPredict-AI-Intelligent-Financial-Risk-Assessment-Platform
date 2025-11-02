"""
Exploratory Data Analysis Page
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import load_data, show_data_info, create_sidebar_info

# Page config
st.set_page_config(page_title="EDA - EMIPredict AI", page_icon="📊", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("📊 Exploratory Data Analysis")
st.markdown("---")

# Load data
@st.cache_data
def get_data():
    return load_data('train')

df = get_data()

if df is not None:
    # Basic info
    st.markdown("## 📋 Dataset Overview")
    show_data_info(df)
    
    st.markdown("---")
    
    # Data preview
    st.markdown("## 👀 Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.markdown("---")
    
    # Target distributions
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Classification Target Distribution")
        if 'emi_eligibility' in df.columns:
            fig = px.pie(
                df, 
                names='emi_eligibility',
                title='EMI Eligibility Distribution',
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Show counts
            counts = df['emi_eligibility'].value_counts()
            st.dataframe(counts, use_container_width=True)
    
    with col2:
        st.markdown("### 💰 Regression Target Distribution")
        if 'max_monthly_emi' in df.columns:
            fig = px.histogram(
                df,
                x='max_monthly_emi',
                nbins=50,
                title='Max Monthly EMI Distribution',
                color_discrete_sequence=['#1f77b4']
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Show statistics
            stats = df['max_monthly_emi'].describe()
            st.dataframe(stats, use_container_width=True)
    
    st.markdown("---")
    
    # Numerical features
    st.markdown("## 📈 Numerical Features Analysis")
    
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remove target columns
    numerical_cols = [col for col in numerical_cols if col not in ['emi_eligibility', 'max_monthly_emi']]
    
    selected_feature = st.selectbox("Select a feature to visualize:", numerical_cols[:10])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"### Distribution of {selected_feature}")
        fig = px.histogram(
            df,
            x=selected_feature,
            nbins=50,
            title=f'{selected_feature} Distribution'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown(f"### Box Plot of {selected_feature}")
        fig = px.box(
            df,
            y=selected_feature,
            title=f'{selected_feature} Box Plot'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Correlation analysis
    st.markdown("## 🔗 Feature Correlations")
    
    # Select top numerical features
    top_features = numerical_cols[:10]
    
    if len(top_features) > 0:
        corr_matrix = df[top_features].corr()
        
        fig = px.imshow(
            corr_matrix,
            text_auto='.2f',
            aspect="auto",
            title="Correlation Heatmap (Top 10 Features)",
            color_continuous_scale='RdBu_r'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    # Categorical features
    st.markdown("## 📊 Categorical Features")
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if len(categorical_cols) > 0:
        selected_cat = st.selectbox("Select a categorical feature:", categorical_cols)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"### {selected_cat} Distribution")
            counts = df[selected_cat].value_counts().head(10)
            fig = px.bar(
                x=counts.index,
                y=counts.values,
                labels={'x': selected_cat, 'y': 'Count'},
                title=f'Top 10 {selected_cat} Values'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown(f"### {selected_cat} Statistics")
            st.dataframe(counts, use_container_width=True)

else:
    st.error("❌ Could not load data. Please ensure the data pipeline has been run.")
    st.info("Run: `python run_pipeline.py`")