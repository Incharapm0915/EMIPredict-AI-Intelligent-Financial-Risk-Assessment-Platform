"""
View summary of all trained models
"""

import mlflow
from src.utils.helpers import print_section

# Set tracking URI
mlflow.set_tracking_uri("mlruns")

print_section("MODEL TRAINING SUMMARY", "=")

# Classification Models
print("\n📊 CLASSIFICATION MODELS")
print("="*80)

class_exp = mlflow.get_experiment_by_name("EMI_Classification")
if class_exp:
    class_runs = mlflow.search_runs(experiment_ids=[class_exp.experiment_id])
    
    print(f"\nTotal Runs: {len(class_runs)}\n")
    
    for idx, run in class_runs.iterrows():
        print(f"Model {idx+1}: {run.get('tags.mlflow.runName', 'Unknown')}")
        print(f"  Accuracy: {run.get('metrics.val_accuracy', 0):.4f}")
        print(f"  F1-Score: {run.get('metrics.val_f1_score', 0):.4f}")
        print()
    
    # Best model
    best_class = class_runs.loc[class_runs['metrics.val_accuracy'].idxmax()]
    print("🏆 BEST CLASSIFICATION MODEL:")
    print(f"   Name: {best_class.get('tags.mlflow.runName', 'Unknown')}")
    print(f"   Accuracy: {best_class.get('metrics.val_accuracy', 0):.4f}")
    print(f"   F1-Score: {best_class.get('metrics.val_f1_score', 0):.4f}")

print("\n" + "="*80)

# Regression Models
print("\n📈 REGRESSION MODELS")
print("="*80)

reg_exp = mlflow.get_experiment_by_name("EMI_Regression")
if reg_exp:
    reg_runs = mlflow.search_runs(experiment_ids=[reg_exp.experiment_id])
    
    print(f"\nTotal Runs: {len(reg_runs)}\n")
    
    for idx, run in reg_runs.iterrows():
        print(f"Model {idx+1}: {run.get('tags.mlflow.runName', 'Unknown')}")
        print(f"  RMSE: {run.get('metrics.val_rmse', 0):.2f}")
        print(f"  R² Score: {run.get('metrics.val_r2_score', 0):.4f}")
        print()
    
    # Best model (lowest RMSE)
    best_reg = reg_runs.loc[reg_runs['metrics.val_rmse'].idxmin()]
    print("🏆 BEST REGRESSION MODEL:")
    print(f"   Name: {best_reg.get('tags.mlflow.runName', 'Unknown')}")
    print(f"   RMSE: {best_reg.get('metrics.val_rmse', 0):.2f}")
    print(f"   R² Score: {best_reg.get('metrics.val_r2_score', 0):.4f}")

print("\n" + "="*80)
print("\n✅ Model training phase complete!")
print("🚀 Ready to build Streamlit application!")
print("="*80)