"""
MLflow configuration and setup
"""

import mlflow
import os
from datetime import datetime


class MLflowConfig:
    """Class to configure MLflow tracking"""
    
    def __init__(self, experiment_name: str = "EMI_Prediction"):
        """
        Initialize MLflow configuration
        
        Args:
            experiment_name: Name of the MLflow experiment
        """
        self.experiment_name = experiment_name
        self.tracking_uri = "mlruns"
        
    def setup_mlflow(self) -> str:
        """
        Setup MLflow tracking
        
        Returns:
            Experiment ID
        """
        # Create mlruns directory if it doesn't exist
        os.makedirs(self.tracking_uri, exist_ok=True)
        
        # Set tracking URI
        mlflow.set_tracking_uri(self.tracking_uri)
        
        # Create or get experiment
        try:
            experiment_id = mlflow.create_experiment(self.experiment_name)
            print(f"✓ Created new experiment: {self.experiment_name}")
        except:
            experiment = mlflow.get_experiment_by_name(self.experiment_name)
            experiment_id = experiment.experiment_id
            print(f"✓ Using existing experiment: {self.experiment_name}")
        
        # Set experiment
        mlflow.set_experiment(self.experiment_name)
        
        print(f"  Experiment ID: {experiment_id}")
        print(f"  Tracking URI: {self.tracking_uri}")
        
        return experiment_id
    
    def start_run(self, run_name: str) -> mlflow.ActiveRun:
        """
        Start a new MLflow run
        
        Args:
            run_name: Name for this run
            
        Returns:
            Active MLflow run
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        full_run_name = f"{run_name}_{timestamp}"
        
        run = mlflow.start_run(run_name=full_run_name)
        print(f"✓ Started MLflow run: {full_run_name}")
        
        return run
    
    def log_params(self, params: dict) -> None:
        """
        Log parameters to MLflow
        
        Args:
            params: Dictionary of parameters
        """
        for key, value in params.items():
            mlflow.log_param(key, value)
        print(f"✓ Logged {len(params)} parameters")
    
    def log_metrics(self, metrics: dict) -> None:
        """
        Log metrics to MLflow
        
        Args:
            metrics: Dictionary of metrics
        """
        for key, value in metrics.items():
            mlflow.log_metric(key, value)
        print(f"✓ Logged {len(metrics)} metrics")
    
    def log_model(self, model, model_name: str) -> None:
        """
        Log model to MLflow
        
        Args:
            model: Trained model object
            model_name: Name for the model
        """
        mlflow.sklearn.log_model(model, model_name)
        print(f"✓ Logged model: {model_name}")
    
    def end_run(self) -> None:
        """End the current MLflow run"""
        mlflow.end_run()
        print("✓ Ended MLflow run")