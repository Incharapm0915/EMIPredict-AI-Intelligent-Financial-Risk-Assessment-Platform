"""
Regression model trainer
"""

import pandas as pd
import numpy as np
import mlflow
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from src.models.base_trainer import BaseTrainer
from src.models.mlflow_config import MLflowConfig


class RegressionTrainer:
    """Train regression models with MLflow tracking"""
    
    def __init__(self, experiment_name: str = "EMI_Regression"):
        """
        Initialize RegressionTrainer
        
        Args:
            experiment_name: MLflow experiment name
        """
        self.mlflow_config = MLflowConfig(experiment_name)
        self.experiment_id = self.mlflow_config.setup_mlflow()
        self.trained_models = {}
    
    def train_linear_regression(self, train_df: pd.DataFrame, 
                               val_df: pd.DataFrame,
                               target_col: str,
                               feature_cols: list = None) -> dict:
        """
        Train Linear Regression model
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            target_col: Target column name
            feature_cols: List of features
        
        Returns:
            Dictionary with model and metrics
        """
        print("="*80)
        print("TRAINING LINEAR REGRESSION")
        print("="*80)
        print()
        
        # Initialize model
        model = LinearRegression()
        trainer = BaseTrainer(model, "Linear_Regression", "regression")
        
        # Prepare data
        X_train, y_train, train_features = trainer.prepare_data(train_df, target_col, feature_cols)
        X_val, y_val, _ = trainer.prepare_data(val_df, target_col, train_features)
        
        print(f"Using {len(train_features)} features consistently")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="Linear_Regression"):
            # Train
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_regression(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_regression(X_val, y_val)
            
            # Display metrics
            print("\n" + "-"*80)
            print("RESULTS:")
            print("-"*80)
            print("\nTraining Metrics:")
            for metric, value in train_metrics.items():
                print(f"  {metric}: {value:.4f}")
            
            print("\nValidation Metrics:")
            for metric, value in val_metrics.items():
                print(f"  {metric}: {value:.4f}")
            print("-"*80)
            
            # Log to MLflow
            params = {
                'model_type': 'Linear Regression',
                'n_features': X_train.shape[1]
            }
            
            trainer.log_to_mlflow(params, train_metrics, val_metrics)
            mlflow.sklearn.log_model(model, "model")
            
            print("\n✓ Model logged to MLflow")
        
        print("\n" + "="*80)
        
        self.trained_models['linear_regression'] = {
            'trainer': trainer,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'features': train_features
        }
        
        return self.trained_models['linear_regression']
    
    def train_random_forest(self, train_df: pd.DataFrame, 
                           val_df: pd.DataFrame,
                           target_col: str,
                           feature_cols: list = None,
                           n_estimators: int = 100) -> dict:
        """
        Train Random Forest Regressor
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            target_col: Target column name
            feature_cols: List of features
            n_estimators: Number of trees
        
        Returns:
            Dictionary with model and metrics
        """
        print("="*80)
        print("TRAINING RANDOM FOREST REGRESSOR")
        print("="*80)
        print()
        
        # Initialize model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        trainer = BaseTrainer(model, "Random_Forest_Regressor", "regression")
        
        # Prepare data
        X_train, y_train, train_features = trainer.prepare_data(train_df, target_col, feature_cols)
        X_val, y_val, _ = trainer.prepare_data(val_df, target_col, train_features)
        
        print(f"Using {len(train_features)} features consistently")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="Random_Forest_Regressor"):
            # Train
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_regression(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_regression(X_val, y_val)
            
            # Display metrics
            print("\n" + "-"*80)
            print("RESULTS:")
            print("-"*80)
            print("\nTraining Metrics:")
            for metric, value in train_metrics.items():
                print(f"  {metric}: {value:.4f}")
            
            print("\nValidation Metrics:")
            for metric, value in val_metrics.items():
                print(f"  {metric}: {value:.4f}")
            print("-"*80)
            
            # Log to MLflow
            params = {
                'model_type': 'Random Forest Regressor',
                'n_estimators': n_estimators,
                'max_depth': 10,
                'random_state': 42,
                'n_features': X_train.shape[1]
            }
            
            trainer.log_to_mlflow(params, train_metrics, val_metrics)
            mlflow.sklearn.log_model(model, "model")
            
            print("\n✓ Model logged to MLflow")
        
        print("\n" + "="*80)
        
        self.trained_models['random_forest'] = {
            'trainer': trainer,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'features': train_features
        }
        
        return self.trained_models['random_forest']
    
    def train_xgboost(self, train_df: pd.DataFrame, 
                     val_df: pd.DataFrame,
                     target_col: str,
                     feature_cols: list = None,
                     n_estimators: int = 100) -> dict:
        """
        Train XGBoost Regressor
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            target_col: Target column name
            feature_cols: List of features
            n_estimators: Number of boosting rounds
        
        Returns:
            Dictionary with model and metrics
        """
        print("="*80)
        print("TRAINING XGBOOST REGRESSOR")
        print("="*80)
        print()
        
        # Initialize model
        model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        trainer = BaseTrainer(model, "XGBoost_Regressor", "regression")
        
        # Prepare data
        X_train, y_train, train_features = trainer.prepare_data(train_df, target_col, feature_cols)
        X_val, y_val, _ = trainer.prepare_data(val_df, target_col, train_features)
        
        print(f"Using {len(train_features)} features consistently")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="XGBoost_Regressor"):
            # Train
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_regression(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_regression(X_val, y_val)
            
            # Display metrics
            print("\n" + "-"*80)
            print("RESULTS:")
            print("-"*80)
            print("\nTraining Metrics:")
            for metric, value in train_metrics.items():
                print(f"  {metric}: {value:.4f}")
            
            print("\nValidation Metrics:")
            for metric, value in val_metrics.items():
                print(f"  {metric}: {value:.4f}")
            print("-"*80)
            
            # Log to MLflow
            params = {
                'model_type': 'XGBoost Regressor',
                'n_estimators': n_estimators,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_features': X_train.shape[1]
            }
            
            trainer.log_to_mlflow(params, train_metrics, val_metrics)
            mlflow.xgboost.log_model(model, "model")
            
            print("\n✓ Model logged to MLflow")
        
        print("\n" + "="*80)
        
        self.trained_models['xgboost'] = {
            'trainer': trainer,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'features': train_features
        }
        
        return self.trained_models['xgboost']