"""
Train first classification model - Logistic Regression
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
from src.models.classification_trainer import ClassificationTrainer
from src.utils.helpers import load_config, print_section


def train_logistic_regression():
    """Train Logistic Regression model"""
    
    print_section("TRAINING FIRST MODEL - LOGISTIC REGRESSION", "=")
    
    # Load configuration
    config = load_config()
    
    # Load processed data
    print("Loading processed data...")
    print("-" * 80)
    
    train_path = os.path.join(config['paths']['processed_data'], 'train.csv')
    val_path = os.path.join(config['paths']['processed_data'], 'validation.csv')
    
    if not os.path.exists(train_path):
        print("❌ Processed data not found!")
        print(f"   Expected: {train_path}")
        print("\n💡 Please run the pipeline first:")
        print("   python run_pipeline.py")
        return
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    print(f"✓ Training data loaded: {train_df.shape}")
    print(f"✓ Validation data loaded: {val_df.shape}")
    print("-" * 80)
    print()
    
    # Get target column
    target_col = config['targets']['classification']
    print(f"Target column: {target_col}\n")
    
    # Initialize trainer
    trainer = ClassificationTrainer(experiment_name="EMI_Classification")
    
    # Train Logistic Regression
    result = trainer.train_logistic_regression(
        train_df=train_df,
        val_df=val_df,
        target_col=target_col,
        feature_cols=None  # Will use all numeric features
    )
    
    # Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETED!")
    print("="*80)
    print("\n📊 View results in MLflow UI:")
    print("   Run: mlflow ui")
    print("   Then open: http://localhost:5000")
    print("\n✅ First model training successful!")
    print("="*80)


if __name__ == "__main__":
    train_logistic_regression()