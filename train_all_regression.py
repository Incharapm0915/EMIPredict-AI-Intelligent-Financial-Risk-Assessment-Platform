"""
Train all regression models
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
from src.models.regression_trainer import RegressionTrainer
from src.utils.helpers import load_config, print_section


def train_all_models():
    """Train all regression models"""
    
    print_section("TRAINING ALL REGRESSION MODELS", "=")
    
    # Load configuration
    config = load_config()
    
    # Load processed data
    print("Loading processed data...")
    print("-" * 80)
    
    train_path = os.path.join(config['paths']['processed_data'], 'train.csv')
    val_path = os.path.join(config['paths']['processed_data'], 'validation.csv')
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    print(f"✓ Training data: {train_df.shape}")
    print(f"✓ Validation data: {val_df.shape}")
    print("-" * 80)
    print()
    
    target_col = config['targets']['regression']
    
    # Initialize trainer
    trainer = RegressionTrainer(experiment_name="EMI_Regression")
    
    results = {}
    
    # Train Model 1: Linear Regression
    print("\n" + "🔹"*40)
    print("MODEL 1/3: LINEAR REGRESSION")
    print("🔹"*40 + "\n")
    results['linear'] = trainer.train_linear_regression(train_df, val_df, target_col)
    
    # Train Model 2: Random Forest
    print("\n" + "🔹"*40)
    print("MODEL 2/3: RANDOM FOREST REGRESSOR")
    print("🔹"*40 + "\n")
    results['random_forest'] = trainer.train_random_forest(train_df, val_df, target_col)
    
    # Train Model 3: XGBoost
    print("\n" + "🔹"*40)
    print("MODEL 3/3: XGBOOST REGRESSOR")
    print("🔹"*40 + "\n")
    results['xgboost'] = trainer.train_xgboost(train_df, val_df, target_col)
    
    # Compare results
    print("\n" + "="*80)
    print("COMPARISON OF ALL MODELS")
    print("="*80)
    
    print("\nValidation RMSE (Lower is Better):")
    print("-" * 80)
    for name, result in results.items():
        rmse = result['val_metrics']['rmse']
        print(f"  {name:20s}: {rmse:.2f}")
    
    print("\nValidation R² Score (Higher is Better):")
    print("-" * 80)
    for name, result in results.items():
        r2 = result['val_metrics']['r2_score']
        print(f"  {name:20s}: {r2:.4f}")
    
    # Find best model (lowest RMSE)
    best_model = min(results.items(), key=lambda x: x[1]['val_metrics']['rmse'])
    
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best_model[0].upper()}")
    print(f"   RMSE: {best_model[1]['val_metrics']['rmse']:.2f}")
    print(f"   R² Score: {best_model[1]['val_metrics']['r2_score']:.4f}")
    print("="*80)
    
    print("\n📊 View all results in MLflow UI:")
    print("   Run: mlflow ui")
    print("   Then open: http://localhost:5000")
    print("\n✅ All regression models trained successfully!")
    print("="*80)


if __name__ == "__main__":
    train_all_models()