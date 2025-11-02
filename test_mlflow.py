"""
Test script for MLflow configuration
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.models.mlflow_config import MLflowConfig
from src.utils.helpers import print_section


def test_mlflow():
    """Test MLflow configuration"""
    
    print_section("MLFLOW SETUP TEST", "=")
    
    # Test 1: Initialize MLflow
    print("Test 1: Initializing MLflow configuration...")
    print("-" * 80)
    mlflow_config = MLflowConfig(experiment_name="EMI_Prediction_Test")
    print("-" * 80)
    print()
    
    # Test 2: Setup MLflow
    print("Test 2: Setting up MLflow tracking...")
    print("-" * 80)
    experiment_id = mlflow_config.setup_mlflow()
    print("-" * 80)
    print()
    
    # Test 3: Start a run
    print("Test 3: Starting MLflow run...")
    print("-" * 80)
    run = mlflow_config.start_run("test_run")
    print("-" * 80)
    print()
    
    # Test 4: Log parameters
    print("Test 4: Logging parameters...")
    print("-" * 80)
    test_params = {
        'model_type': 'test',
        'learning_rate': 0.01,
        'n_estimators': 100
    }
    mlflow_config.log_params(test_params)
    print("-" * 80)
    print()
    
    # Test 5: Log metrics
    print("Test 5: Logging metrics...")
    print("-" * 80)
    test_metrics = {
        'accuracy': 0.85,
        'precision': 0.82,
        'recall': 0.88
    }
    mlflow_config.log_metrics(test_metrics)
    print("-" * 80)
    print()
    
    # Test 6: End run
    print("Test 6: Ending MLflow run...")
    print("-" * 80)
    mlflow_config.end_run()
    print("-" * 80)
    print()
    
    print_section("MLFLOW TEST COMPLETED", "=")
    print("✅ MLflow is configured and working!")
    print(f"📊 Check your experiments at: mlruns/")
    print()


if __name__ == "__main__":
    test_mlflow()