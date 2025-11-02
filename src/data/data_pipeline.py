"""
Complete data processing pipeline
"""

import pandas as pd
import os
from typing import Tuple, Dict
from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer


class DataPipeline:
    """Complete pipeline for data processing"""
    
    def __init__(self, config: dict):
        """
        Initialize DataPipeline
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.raw_data = None
        self.processed_data = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
    
    def load_raw_data(self) -> pd.DataFrame:
        """
        Load raw data from CSV
        
        Returns:
            Raw DataFrame
        """
        print("Step 1: Loading raw data...")
        print("-" * 80)
        loader = DataLoader(self.config['paths']['raw_data'])
        self.raw_data = loader.load_data()
        print("-" * 80)
        print()
        return self.raw_data
    
    def preprocess_data(self) -> pd.DataFrame:
        """
        Apply preprocessing steps
        
        Returns:
            Preprocessed DataFrame
        """
        print("Step 2: Preprocessing data...")
        print("-" * 80)
        
        preprocessor = DataPreprocessor(self.raw_data)
        
        # Remove duplicates
        preprocessor.remove_duplicates()
        print()
        
        # Handle missing values
        preprocessor.handle_missing_values(strategy='drop')
        print()
        
        self.processed_data = preprocessor.get_processed_data()
        print(f"✓ Preprocessing completed")
        print(f"  Final shape: {self.processed_data.shape}")
        print("-" * 80)
        print()
        
        return self.processed_data
    
    def engineer_features(self) -> pd.DataFrame:
        """
        Create new features
        
        Returns:
            DataFrame with engineered features
        """
        print("Step 3: Engineering features...")
        print("-" * 80)
        
        engineer = FeatureEngineer(self.processed_data)
        
        # Create various features
        engineer.create_financial_ratios()
        engineer.create_affordability_features()
        engineer.create_demographic_features()
        
        # Encode categorical features
        categorical_cols = self.config['features']['categorical']
        existing_categorical = [col for col in categorical_cols if col in engineer.data.columns]
        engineer.encode_categorical_features(existing_categorical)
        
        self.processed_data = engineer.get_engineered_data()
        
        print(f"\n✓ Feature engineering completed")
        print(f"  Total features: {self.processed_data.shape[1]}")
        print("-" * 80)
        print()
        
        return self.processed_data
    
    def split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        print("Step 4: Splitting data...")
        print("-" * 80)
        
        preprocessor = DataPreprocessor(self.processed_data)
        
        self.train_data, self.val_data, self.test_data = preprocessor.split_data(
            target_column=self.config['targets']['classification'],
            train_size=self.config['data_split']['train_size'],
            val_size=self.config['data_split']['val_size'],
            test_size=self.config['data_split']['test_size'],
            random_state=self.config['data_split']['random_state']
        )
        
        print("-" * 80)
        print()
        
        return self.train_data, self.val_data, self.test_data
    
    def save_processed_data(self) -> Dict[str, str]:
        """
        Save processed datasets to CSV files
        
        Returns:
            Dictionary with saved file paths
        """
        print("Step 5: Saving processed data...")
        print("-" * 80)
        
        output_dir = self.config['paths']['processed_data']
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = {}
        
        # Save train data
        train_path = os.path.join(output_dir, 'train.csv')
        self.train_data.to_csv(train_path, index=False)
        saved_files['train'] = train_path
        print(f"✓ Saved training data: {train_path}")
        print(f"  Shape: {self.train_data.shape}")
        
        # Save validation data
        val_path = os.path.join(output_dir, 'validation.csv')
        self.val_data.to_csv(val_path, index=False)
        saved_files['validation'] = val_path
        print(f"✓ Saved validation data: {val_path}")
        print(f"  Shape: {self.val_data.shape}")
        
        # Save test data
        test_path = os.path.join(output_dir, 'test.csv')
        self.test_data.to_csv(test_path, index=False)
        saved_files['test'] = test_path
        print(f"✓ Saved test data: {test_path}")
        print(f"  Shape: {self.test_data.shape}")
        
        print("-" * 80)
        print()
        
        return saved_files
    
    def run_complete_pipeline(self) -> Dict[str, str]:
        """
        Run the complete data processing pipeline
        
        Returns:
            Dictionary with saved file paths
        """
        print("="*80)
        print("RUNNING COMPLETE DATA PIPELINE")
        print("="*80)
        print()
        
        # Execute all steps
        self.load_raw_data()
        self.preprocess_data()
        self.engineer_features()
        self.split_data()
        saved_files = self.save_processed_data()
        
        print("="*80)
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print("="*80)
        print()
        
        return saved_files