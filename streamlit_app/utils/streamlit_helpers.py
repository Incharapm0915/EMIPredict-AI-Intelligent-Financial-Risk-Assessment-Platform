"""
Helper functions for Streamlit app
"""

import streamlit as st
import pandas as pd
import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)


def load_config():
    """Load project configuration"""
    from src.utils.helpers import load_config as load_cfg
    return load_cfg()


def load_data(data_type='train'):
    """
    Load processed data
    
    Args:
        data_type: 'train', 'validation', or 'test'
    
    Returns:
        DataFrame
    """
    config = load_config()
    filepath = os.path.join(
        project_root,
        config['paths']['processed_data'],
        f'{data_type}.csv'
    )
    
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    else:
        st.error(f"Data file not found: {filepath}")
        return None


def display_metric_card(title, value, delta=None):
    """
    Display a metric card
    
    Args:
        title: Metric title
        value: Metric value
        delta: Optional delta value
    """
    st.metric(label=title, value=value, delta=delta)


def create_sidebar_info():
    """Create sidebar with project information"""
    st.sidebar.markdown("### 💰 EMIPredict AI")
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Version**: 1.0.0
    
    **Features**:
    - Classification Models (3)
    - Regression Models (3)
    - MLflow Tracking
    - Real-time Predictions
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.success("✅ All systems operational")


def show_data_info(df):
    """
    Show basic information about DataFrame
    
    Args:
        df: DataFrame to analyze
    """
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    
    with col2:
        st.metric("Total Columns", len(df.columns))
    
    with col3:
        missing = df.isnull().sum().sum()
        st.metric("Missing Values", missing)