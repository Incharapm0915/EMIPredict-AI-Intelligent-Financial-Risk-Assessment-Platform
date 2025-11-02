"""
Train all classification models
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
from src.models.classification_trainer import ClassificationTrainer
from src.utils.helpers import load_config, print_section


def train_all_models():
    """Train all classification models"""
    
    print_section("TRAINING ALL CLASSIFICATION MODELS", "=")
    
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
    
    target_col = config['targets']['classification']
    
    # Initialize trainer
    trainer = ClassificationTrainer(experiment_name="EMI_Classification")
    
    results = {}
    
    # Train Model 1: Logistic Regression
    print("\n" + "🔹"*40)
    print("MODEL 1/3: LOGISTIC REGRESSION")
    print("🔹"*40 + "\n")
    results['logistic'] = trainer.train_logistic_regression(train_df, val_df, target_col)
    
    # Train Model 2: Random Forest
    print("\n" + "🔹"*40)
    print("MODEL 2/3: RANDOM FOREST")
    print("🔹"*40 + "\n")
    results['random_forest'] = trainer.train_random_forest(train_df, val_df, target_col)
    
    # Train Model 3: XGBoost
    print("\n" + "🔹"*40)
    print("MODEL 3/3: XGBOOST")
    print("🔹"*40 + "\n")
    results['xgboost'] = trainer.train_xgboost(train_df, val_df, target_col)
    
    # Compare results
    print("\n" + "="*80)
    print("COMPARISON OF ALL MODELS")
    print("="*80)
    
    print("\nValidation Accuracy:")
    print("-" * 80)
    for name, result in results.items():
        acc = result['val_metrics']['accuracy']
        print(f"  {name:20s}: {acc:.4f}")
    
    print("\nValidation F1-Score:")
    print("-" * 80)
    for name, result in results.items():
        f1 = result['val_metrics']['f1_score']
        print(f"  {name:20s}: {f1:.4f}")
    
    # Find best model
    best_model = max(results.items(), key=lambda x: x[1]['val_metrics']['accuracy'])
    
    print("\n" + "="*80)
    print(f"🏆 BEST MODEL: {best_model[0].upper()}")
    print(f"   Accuracy: {best_model[1]['val_metrics']['accuracy']:.4f}")
    print("="*80)
    
    print("\n📊 View all results in MLflow UI:")
    print("   Run: mlflow ui")
    print("   Then open: http://localhost:5000")
    print("\n✅ All classification models trained successfully!")
    print("="*80)


if __name__ == "__main__":
    train_all_models()