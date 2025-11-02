"""
Data Management Page - CRUD Operations
"""

import streamlit as st
import pandas as pd
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import load_data, create_sidebar_info, load_config

# Page config
st.set_page_config(page_title="Data Management - EMIPredict AI", page_icon="⚙️", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("⚙️ Data Management")
st.markdown("### Manage financial records - Create, Read, Update, Delete")
st.markdown("---")

# Initialize session state for data
if 'data' not in st.session_state:
    st.session_state.data = load_data('train')
    if st.session_state.data is not None:
        st.session_state.data = st.session_state.data.head(100)  # Load first 100 for demo

# Operation selector
st.markdown("## 🔧 Select Operation")

operation = st.radio(
    "Choose an operation:",
    ["📖 View Data", "➕ Create Record", "✏️ Update Record", "🗑️ Delete Record"],
    horizontal=True
)

st.markdown("---")

# VIEW DATA
if operation == "📖 View Data":
    st.markdown("## 📖 View Financial Records")
    
    if st.session_state.data is not None:
        # Filters
        col1, col2, col3 = st.columns(3)
        
        with col1:
            search_term = st.text_input("🔍 Search by any column:")
        
        with col2:
            if 'emi_eligibility' in st.session_state.data.columns:
                filter_eligibility = st.multiselect(
                    "Filter by Eligibility:",
                    st.session_state.data['emi_eligibility'].unique()
                )
        
        with col3:
            if 'credit_score' in st.session_state.data.columns:
                min_credit = st.slider("Minimum Credit Score:", 300, 850, 300)
        
        # Apply filters
        filtered_data = st.session_state.data.copy()
        
        if search_term:
            mask = filtered_data.astype(str).apply(lambda x: x.str.contains(search_term, case=False)).any(axis=1)
            filtered_data = filtered_data[mask]
        
        if 'filter_eligibility' in locals() and filter_eligibility:
            filtered_data = filtered_data[filtered_data['emi_eligibility'].isin(filter_eligibility)]
        
        if 'credit_score' in filtered_data.columns:
            filtered_data = filtered_data[filtered_data['credit_score'] >= min_credit]
        
        # Display
        st.info(f"Showing {len(filtered_data)} records")
        st.dataframe(filtered_data, use_container_width=True, height=400)
        
        # Download option
        csv = filtered_data.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data as CSV",
            data=csv,
            file_name="filtered_financial_data.csv",
            mime="text/csv"
        )
    else:
        st.error("No data available")

# CREATE RECORD
elif operation == "➕ Create Record":
    st.markdown("## ➕ Create New Financial Record")
    
    with st.form("create_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", 25, 60, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            monthly_salary = st.number_input("Monthly Salary (₹)", 15000, 200000, 50000)
            credit_score = st.number_input("Credit Score", 300, 850, 650)
        
        with col2:
            marital_status = st.selectbox("Marital Status", ["Single", "Married"])
            education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])
            bank_balance = st.number_input("Bank Balance (₹)", 0, 5000000, 100000)
            emi_eligibility = st.selectbox("EMI Eligibility", ["Eligible", "High_Risk", "Not_Eligible"])
        
        submitted = st.form_submit_button("✅ Create Record", type="primary")
        
        if submitted:
            new_record = {
                'age': age,
                'gender': gender,
                'marital_status': marital_status,
                'education': education,
                'monthly_salary': monthly_salary,
                'credit_score': credit_score,
                'bank_balance': bank_balance,
                'emi_eligibility': emi_eligibility
            }
            
            # Add to dataframe
            if st.session_state.data is not None:
                new_df = pd.DataFrame([new_record])
                st.session_state.data = pd.concat([st.session_state.data, new_df], ignore_index=True)
                st.success("✅ Record created successfully!")
                st.balloons()
            else:
                st.error("Cannot create record - no data loaded")

# UPDATE RECORD
elif operation == "✏️ Update Record":
    st.markdown("## ✏️ Update Existing Record")
    
    if st.session_state.data is not None and len(st.session_state.data) > 0:
        # Select record to update
        record_index = st.selectbox(
            "Select record to update (by index):",
            range(len(st.session_state.data))
        )
        
        # Show current values
        st.markdown("### Current Values:")
        st.dataframe(st.session_state.data.iloc[[record_index]], use_container_width=True)
        
        st.markdown("---")
        st.markdown("### Update Values:")
        
        with st.form("update_form"):
            col1, col2 = st.columns(2)
            
            current_record = st.session_state.data.iloc[record_index]
            
            with col1:
                age = st.number_input("Age", 25, 60, int(current_record.get('age', 35)))
                monthly_salary = st.number_input("Monthly Salary (₹)", 15000, 200000, 
                                                int(current_record.get('monthly_salary', 50000)))
            
            with col2:
                credit_score = st.number_input("Credit Score", 300, 850, 
                                              int(current_record.get('credit_score', 650)))
                bank_balance = st.number_input("Bank Balance (₹)", 0, 5000000, 
                                              int(current_record.get('bank_balance', 100000)))
            
            submitted = st.form_submit_button("✅ Update Record", type="primary")
            
            if submitted:
                st.session_state.data.at[record_index, 'age'] = age
                st.session_state.data.at[record_index, 'monthly_salary'] = monthly_salary
                st.session_state.data.at[record_index, 'credit_score'] = credit_score
                st.session_state.data.at[record_index, 'bank_balance'] = bank_balance
                
                st.success("✅ Record updated successfully!")
                st.balloons()
    else:
        st.warning("No data available to update")

# DELETE RECORD
elif operation == "🗑️ Delete Record":
    st.markdown("## 🗑️ Delete Record")
    
    if st.session_state.data is not None and len(st.session_state.data) > 0:
        # Select record to delete
        record_index = st.selectbox(
            "Select record to delete (by index):",
            range(len(st.session_state.data))
        )
        
        # Show record to be deleted
        st.markdown("### Record to Delete:")
        st.dataframe(st.session_state.data.iloc[[record_index]], use_container_width=True)
        
        st.warning("⚠️ This action cannot be undone!")
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("🗑️ Confirm Delete", type="primary"):
                st.session_state.data = st.session_state.data.drop(record_index).reset_index(drop=True)
                st.success("✅ Record deleted successfully!")
                st.rerun()
        
        with col2:
            if st.button("❌ Cancel"):
                st.info("Delete operation cancelled")
    else:
        st.warning("No data available to delete")

st.markdown("---")

# Data statistics
if st.session_state.data is not None:
    st.markdown("## 📊 Data Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(st.session_state.data))
    
    with col2:
        st.metric("Total Columns", len(st.session_state.data.columns))
    
    with col3:
        missing = st.session_state.data.isnull().sum().sum()
        st.metric("Missing Values", missing)
    
    with col4:
        duplicates = st.session_state.data.duplicated().sum()
        st.metric("Duplicates", duplicates)

st.markdown("---")
st.info("💡 **Note**: Changes are made in memory only. To persist changes, implement database integration.")