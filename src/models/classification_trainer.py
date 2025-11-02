"""
Classification model trainer
"""

import pandas as pd
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from src.models.base_trainer import BaseTrainer
from src.models.mlflow_config import MLflowConfig


class ClassificationTrainer:
    """Train classification models with MLflow tracking"""
    
    def __init__(self, experiment_name: str = "EMI_Classification"):
        """
        Initialize ClassificationTrainer
        
        Args:
            experiment_name: MLflow experiment name
        """
        self.mlflow_config = MLflowConfig(experiment_name)
        self.experiment_id = self.mlflow_config.setup_mlflow()
        self.trained_models = {}
    
    def train_logistic_regression(self, train_df: pd.DataFrame, 
                                  val_df: pd.DataFrame,
                                  target_col: str,
                                  feature_cols: list = None) -> dict:
        """
        Train Logistic Regression model
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            target_col: Target column name
            feature_cols: List of features (None = all numeric)
        
        Returns:
            Dictionary with model and metrics
        """
        print("="*80)
        print("TRAINING LOGISTIC REGRESSION")
        print("="*80)
        print()
        
        # Initialize model
        model = LogisticRegression(max_iter=2000, random_state=42)  # Increased iterations
        trainer = BaseTrainer(model, "Logistic_Regression", "classification")
        
        # Prepare training data and get feature names
        X_train, y_train, train_features = trainer.prepare_data(train_df, target_col, feature_cols)
        
        # Use the SAME features for validation
        X_val, y_val, _ = trainer.prepare_data(val_df, target_col, train_features)
        
        print(f"Using {len(train_features)} features consistently across datasets")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="Logistic_Regression"):
            # Train model
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_classification(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_classification(X_val, y_val)
            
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
                'model_type': 'Logistic Regression',
                'max_iter': 2000,
                'random_state': 42,
                'n_features': X_train.shape[1]
            }
            
            trainer.log_to_mlflow(params, train_metrics, val_metrics)
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            print("\n✓ Model logged to MLflow")
        
        print("\n" + "="*80)
        
        self.trained_models['logistic_regression'] = {
            'trainer': trainer,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'features': train_features
        }
        
        return self.trained_models['logistic_regression']
    
    def train_random_forest(self, train_df: pd.DataFrame, 
                           val_df: pd.DataFrame,
                           target_col: str,
                           feature_cols: list = None,
                           n_estimators: int = 100) -> dict:
        """
        Train Random Forest Classifier
        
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
        print("TRAINING RANDOM FOREST")
        print("="*80)
        print()
        
        # Initialize model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        trainer = BaseTrainer(model, "Random_Forest", "classification")
        
        # Prepare data
        X_train, y_train, train_features = trainer.prepare_data(train_df, target_col, feature_cols)
        X_val, y_val, _ = trainer.prepare_data(val_df, target_col, train_features)
        
        print(f"Using {len(train_features)} features consistently")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="Random_Forest"):
            # Train
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_classification(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_classification(X_val, y_val)
            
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
                'model_type': 'Random Forest',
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
        Train XGBoost Classifier
        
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
        print("TRAINING XGBOOST")
        print("="*80)
        print()
        
        # Initialize model
        model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        trainer = BaseTrainer(model, "XGBoost", "classification")
        
        # Prepare data WITH target encoding for XGBoost
        X_train, y_train, train_features = trainer.prepare_data(
            train_df, target_col, feature_cols, encode_target=True
        )
        X_val, y_val, _ = trainer.prepare_data(
            val_df, target_col, train_features, encode_target=True
        )
        
        print(f"Using {len(train_features)} features consistently")
        print()
        
        # Start MLflow run
        with mlflow.start_run(run_name="XGBoost"):
            # Train
            trainer.train(X_train, y_train)
            
            # Evaluate
            print("\nEvaluating on training set...")
            train_metrics = trainer.evaluate_classification(X_train, y_train)
            
            print("Evaluating on validation set...")
            val_metrics = trainer.evaluate_classification(X_val, y_val)
            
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
                'model_type': 'XGBoost',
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