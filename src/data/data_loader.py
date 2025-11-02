"""
Data loading and validation module
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict
import os


class DataLoader:
    """Class to handle data loading and initial validation"""
    
    def __init__(self, filepath: str):
        """
        Initialize DataLoader
        
        Args:
            filepath: Path to the dataset CSV file
        """
        self.filepath = filepath
        self.data = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load dataset from CSV file
        
        Returns:
            Loaded DataFrame
        """
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Dataset not found at: {self.filepath}")
        
        print(f"Loading data from: {self.filepath}")
        self.data = pd.read_csv(self.filepath)
        print(f"✓ Data loaded successfully!")
        print(f"  Shape: {self.data.shape}")
        
        return self.data
    
    def get_basic_info(self) -> Dict:
        """
        Get basic information about the dataset
        
        Returns:
            Dictionary containing basic dataset information
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = {
            'total_rows': len(self.data),
            'total_columns': len(self.data.columns),
            'memory_usage': f"{self.data.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
            'column_names': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict()
        }
        
        return info
    
    def check_missing_values(self) -> pd.DataFrame:
        """
        Check for missing values in the dataset
        
        Returns:
            DataFrame with missing value statistics
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        missing_data = pd.DataFrame({
            'Column': self.data.columns,
            'Missing_Count': self.data.isnull().sum().values,
            'Missing_Percentage': (self.data.isnull().sum().values / len(self.data) * 100).round(2)
        })
        
        missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values(
            'Missing_Count', ascending=False
        )
        
        return missing_data
    
    def check_duplicates(self) -> int:
        """
        Check for duplicate rows
        
        Returns:
            Number of duplicate rows
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        duplicates = self.data.duplicated().sum()
        return duplicates
    
    def get_column_types(self) -> Dict:
        """
        Categorize columns by data type
        
        Returns:
            Dictionary with numerical and categorical columns
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.data.select_dtypes(include=['object']).columns.tolist()
        
        return {
            'numerical': numerical_cols,
            'categorical': categorical_cols,
            'total_numerical': len(numerical_cols),
            'total_categorical': len(categorical_cols)
        }
    
    def display_sample(self, n: int = 5) -> pd.DataFrame:
        """
        Display sample rows from the dataset
        
        Args:
            n: Number of rows to display
            
        Returns:
            Sample DataFrame
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        return self.data.head(n)