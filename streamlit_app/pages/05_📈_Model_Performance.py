"""
Model Performance Page - MLflow Integration
"""

import streamlit as st
import pandas as pd
import mlflow
import plotly.express as px
import plotly.graph_objects as go
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(project_root)

from streamlit_app.utils.streamlit_helpers import create_sidebar_info

# Page config
st.set_page_config(page_title="Model Performance - EMIPredict AI", page_icon="📈", layout="wide")

# Sidebar
create_sidebar_info()

# Title
st.title("📈 Model Performance Dashboard")
st.markdown("### Compare and analyze ML models tracked with MLflow")
st.markdown("---")

# Set MLflow tracking URI
mlflow.set_tracking_uri(os.path.join(project_root, "mlruns"))

# Get experiments
@st.cache_data
def get_experiments():
    return mlflow.search_experiments()

try:
    experiments = get_experiments()
    
    if len(experiments) > 0:
        # Select experiment
        st.markdown("## 🔬 Select Experiment")
        
        exp_names = [exp.name for exp in experiments if exp.lifecycle_stage == 'active']
        
        if len(exp_names) > 0:
            selected_exp = st.selectbox("Choose an experiment:", exp_names)
            
            # Get experiment by name
            experiment = mlflow.get_experiment_by_name(selected_exp)
            
            if experiment:
                st.markdown("---")
                
                # Get runs for this experiment
                runs_df = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
                
                if len(runs_df) > 0:
                    st.markdown(f"## 📊 {selected_exp} - Results")
                    st.success(f"Found {len(runs_df)} trained models")
                    
                    # Summary metrics
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Runs", len(runs_df))
                    
                    with col2:
                        successful = len(runs_df[runs_df['status'] == 'FINISHED'])
                        st.metric("Successful Runs", successful)
                    
                    with col3:
                        if 'tags.mlflow.runName' in runs_df.columns:
                            st.metric("Models", runs_df['tags.mlflow.runName'].nunique())
                    
                    st.markdown("---")
                    
                    # Model comparison
                    st.markdown("### 🏆 Model Comparison")
                    
                    # Prepare data for comparison
                    comparison_data = []
                    
                    for idx, run in runs_df.iterrows():
                        model_name = run.get('tags.mlflow.runName', f'Run {idx+1}')
                        
                        if 'Classification' in selected_exp:
                            comparison_data.append({
                                'Model': model_name,
                                'Accuracy': run.get('metrics.val_accuracy', 0),
                                'Precision': run.get('metrics.val_precision', 0),
                                'Recall': run.get('metrics.val_recall', 0),
                                'F1-Score': run.get('metrics.val_f1_score', 0)
                            })
                        else:  # Regression
                            comparison_data.append({
                                'Model': model_name,
                                'RMSE': run.get('metrics.val_rmse', 0),
                                'MAE': run.get('metrics.val_mae', 0),
                                'R² Score': run.get('metrics.val_r2_score', 0)
                            })
                    
                    comparison_df = pd.DataFrame(comparison_data)
                    
                    # Display comparison table
                    st.dataframe(comparison_df, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # Visualizations
                    if 'Classification' in selected_exp:
                        st.markdown("### 📊 Classification Metrics Comparison")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Accuracy comparison
                            fig = px.bar(
                                comparison_df,
                                x='Model',
                                y='Accuracy',
                                title='Model Accuracy Comparison',
                                color='Accuracy',
                                color_continuous_scale='Blues'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with col2:
                            # F1-Score comparison
                            fig = px.bar(
                                comparison_df,
                                x='Model',
                                y='F1-Score',
                                title='Model F1-Score Comparison',
                                color='F1-Score',
                                color_continuous_scale='Greens'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # All metrics radar chart
                        st.markdown("### 🎯 Overall Model Performance")
                        
                        fig = go.Figure()
                        
                        for idx, row in comparison_df.iterrows():
                            fig.add_trace(go.Scatterpolar(
                                r=[row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score']],
                                theta=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                                fill='toself',
                                name=row['Model']
                            ))
                        
                        fig.update_layout(
                            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                            showlegend=True,
                            title='Model Performance Radar Chart'
                        )
                        
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Best model
                        best_model = comparison_df.loc[comparison_df['Accuracy'].idxmax()]
                        st.success(f"🏆 **Best Model**: {best_model['Model']} with Accuracy: {best_model['Accuracy']:.4f}")
                    
                    else:  # Regression
                        st.markdown("### 📊 Regression Metrics Comparison")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # RMSE comparison (lower is better)
                            fig = px.bar(
                                comparison_df,
                                x='Model',
                                y='RMSE',
                                title='Model RMSE Comparison (Lower is Better)',
                                color='RMSE',
                                color_continuous_scale='Reds_r'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with col2:
                            # R² Score comparison
                            fig = px.bar(
                                comparison_df,
                                x='Model',
                                y='R² Score',
                                title='Model R² Score Comparison',
                                color='R² Score',
                                color_continuous_scale='Blues'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        
                        # Best model
                        best_model = comparison_df.loc[comparison_df['RMSE'].idxmin()]
                        st.success(f"🏆 **Best Model**: {best_model['Model']} with RMSE: {best_model['RMSE']:.2f}")
                    
                    st.markdown("---")
                    
                    # Detailed run information
                    st.markdown("### 🔍 Detailed Run Information")
                    
                    selected_run = st.selectbox(
                        "Select a run to view details:",
                        runs_df['tags.mlflow.runName'].tolist() if 'tags.mlflow.runName' in runs_df.columns else range(len(runs_df))
                    )
                    
                    run_details = runs_df[runs_df['tags.mlflow.runName'] == selected_run].iloc[0]
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Parameters:**")
                        params = {k.replace('params.', ''): v for k, v in run_details.items() if k.startswith('params.')}
                        st.json(params)
                    
                    with col2:
                        st.markdown("**Metrics:**")
                        metrics = {k.replace('metrics.', ''): v for k, v in run_details.items() if k.startswith('metrics.')}
                        st.json(metrics)
                
                else:
                    st.warning("No runs found for this experiment")
        else:
            st.warning("No active experiments found")
    else:
        st.warning("No experiments found in MLflow")

except Exception as e:
    st.error(f"Error loading MLflow data: {e}")
    st.info("Make sure you have trained models and MLflow is properly configured")

st.markdown("---")

# MLflow UI link
st.markdown("### 🔗 MLflow UI")
st.info("💡 For more detailed analysis, launch MLflow UI:")
st.code("mlflow ui", language="bash")
st.markdown("Then visit: http://localhost:5000")