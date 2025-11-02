"""
Base trainer class for ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple
import mlflow
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os


class BaseTrainer:
    """Base class for model training with MLflow tracking"""
    
    def __init__(self, model, model_name: str, task_type: str = 'classification'):
        """
        Initialize BaseTrainer
        
        Args:
            model: Sklearn model instance
            model_name: Name of the model
            task_type: 'classification' or 'regression'
        """
        self.model = model
        self.model_name = model_name
        self.task_type = task_type
        self.is_trained = False
        self.label_encoder = None  # ADD THIS LINE
    
    def prepare_data(self, df: pd.DataFrame, target_col: str, 
                     feature_cols: list = None, encode_target: bool = False) -> Tuple:
        """
        Prepare features and target from DataFrame
        
        Args:
            df: Input DataFrame
            target_col: Target column name
            feature_cols: List of feature columns (if None, use all except target)
            encode_target: Whether to encode target labels to numeric
        
        Returns:
            Tuple of (X, y, feature_cols) or (X, y, feature_cols, label_encoder)
        """
        if feature_cols is None:
            # Use all numeric columns except target
            feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if target_col in feature_cols:
                feature_cols.remove(target_col)
        
        # Filter to only use columns that exist in this DataFrame
        available_cols = [col for col in feature_cols if col in df.columns]
        
        if len(available_cols) != len(feature_cols):
            missing = set(feature_cols) - set(available_cols)
            print(f"⚠️  Warning: {len(missing)} features not found in data")
        
        X = df[available_cols].values
        y_raw = df[target_col].values
        
        # Encode target if needed (for models that need numeric labels)
        if encode_target and self.task_type == 'classification':
            if self.label_encoder is None:
                self.label_encoder = LabelEncoder()
                y = self.label_encoder.fit_transform(y_raw)
                print(f"✓ Encoded target labels: {list(self.label_encoder.classes_)}")
            else:
                y = self.label_encoder.transform(y_raw)
        else:
            y = y_raw
        
        print(f"✓ Prepared data: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y, available_cols
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        print(f"Training {self.model_name}...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print(f"✓ {self.model_name} trained successfully")
    
    def predict(self, X: np.ndarray, decode_labels: bool = False) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features
            decode_labels: Whether to decode numeric predictions back to original labels
        
        Returns:
            Predictions
        """
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        
        y_pred = self.model.predict(X)
        
        # Decode labels if encoded
        if decode_labels and self.label_encoder is not None:
            y_pred = self.label_encoder.inverse_transform(y_pred)
        
        return y_pred
    
    def evaluate_classification(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate classification model
        
        Args:
            X: Features
            y_true: True labels
        
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        return metrics
    
    def evaluate_regression(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate regression model
        
        Args:
            X: Features
            y_true: True values
        
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        
        mse = mean_squared_error(y_true, y_pred)
        
        metrics = {
            'rmse': np.sqrt(mse),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred),
            'mse': mse
        }
        
        return metrics
    
    def log_to_mlflow(self, params: Dict[str, Any], 
                      train_metrics: Dict[str, float],
                      val_metrics: Dict[str, float]) -> None:
        """
        Log parameters and metrics to MLflow
        
        Args:
            params: Model parameters
            train_metrics: Training metrics
            val_metrics: Validation metrics
        """
        # Log parameters
        for key, value in params.items():
            mlflow.log_param(key, value)
        
        # Log training metrics
        for key, value in train_metrics.items():
            mlflow.log_metric(f"train_{key}", value)
        
        # Log validation metrics
        for key, value in val_metrics.items():
            mlflow.log_metric(f"val_{key}", value)
        
        print(f"✓ Logged parameters and metrics to MLflow")
    
    def save_model(self, filepath: str) -> None:
        """
        Save model to file
        
        Args:
            filepath: Path to save model
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"✓ Model saved to: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load model from file
        
        Args:
            filepath: Path to load model from
        """
        self.model = joblib.load(filepath)
        self.is_trained = True
        print(f"✓ Model loaded from: {filepath}")