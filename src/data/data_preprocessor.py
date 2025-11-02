"""
Data preprocessing module
"""

import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """Class to handle data preprocessing operations"""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize DataPreprocessor
        
        Args:
            data: DataFrame to preprocess
        """
        self.data = data.copy()
        self.original_shape = data.shape
    
    def handle_missing_values(self, strategy: str = 'drop') -> pd.DataFrame:
        """
        Handle missing values in the dataset
        
        Args:
            strategy: Strategy to handle missing values
                     'drop' - drop rows with missing values
                     'fill_mean' - fill with mean for numerical
                     'fill_mode' - fill with mode for categorical
        
        Returns:
            DataFrame with missing values handled
        """
        if strategy == 'drop':
            self.data = self.data.dropna()
            print(f"✓ Dropped rows with missing values")
            
        elif strategy == 'fill_mean':
            numerical_cols = self.data.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if self.data[col].isnull().sum() > 0:
                    mean_val = self.data[col].mean()
                    self.data[col].fillna(mean_val, inplace=True)
            print(f"✓ Filled missing numerical values with mean")
            
        elif strategy == 'fill_mode':
            categorical_cols = self.data.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if self.data[col].isnull().sum() > 0:
                    mode_val = self.data[col].mode()[0]
                    self.data[col].fillna(mode_val, inplace=True)
            print(f"✓ Filled missing categorical values with mode")
        
        print(f"  Shape before: {self.original_shape}")
        print(f"  Shape after: {self.data.shape}")
        
        return self.data
    
    def remove_duplicates(self) -> pd.DataFrame:
        """
        Remove duplicate rows
        
        Returns:
            DataFrame with duplicates removed
        """
        before_count = len(self.data)
        self.data = self.data.drop_duplicates()
        after_count = len(self.data)
        
        removed = before_count - after_count
        print(f"✓ Removed {removed} duplicate rows")
        print(f"  Rows before: {before_count}")
        print(f"  Rows after: {after_count}")
        
        return self.data
    
    def convert_data_types(self, column_types: dict) -> pd.DataFrame:
        """
        Convert columns to specified data types
        
        Args:
            column_types: Dictionary mapping column names to data types
        
        Returns:
            DataFrame with converted types
        """
        for col, dtype in column_types.items():
            if col in self.data.columns:
                try:
                    if dtype == 'numeric':
                        self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
                    elif dtype == 'category':
                        self.data[col] = self.data[col].astype('category')
                    elif dtype == 'string':
                        self.data[col] = self.data[col].astype('string')
                    print(f"✓ Converted {col} to {dtype}")
                except Exception as e:
                    print(f"⚠️  Could not convert {col}: {e}")
        
        return self.data
    
    def remove_outliers(self, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
        """
        Remove outliers from specified columns
        
        Args:
            columns: List of column names to check for outliers
            method: Method to detect outliers ('iqr' or 'zscore')
        
        Returns:
            DataFrame with outliers removed
        """
        before_count = len(self.data)
        
        if method == 'iqr':
            for col in columns:
                if col in self.data.columns:
                    col_data = pd.to_numeric(self.data[col], errors='coerce')
                    Q1 = col_data.quantile(0.25)
                    Q3 = col_data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    self.data = self.data[
                        (col_data >= lower_bound) & (col_data <= upper_bound)
                    ]
        
        after_count = len(self.data)
        removed = before_count - after_count
        
        print(f"✓ Removed {removed} outlier rows using {method} method")
        print(f"  Rows before: {before_count}")
        print(f"  Rows after: {after_count}")
        
        return self.data
    
    def split_data(self, target_column: str, 
                   train_size: float = 0.7,
                   val_size: float = 0.15,
                   test_size: float = 0.15,
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets
        
        Args:
            target_column: Name of target column
            train_size: Proportion for training set
            val_size: Proportion for validation set
            test_size: Proportion for test set
            random_state: Random seed for reproducibility
        
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # First split: train and temp (val + test)
        train_df, temp_df = train_test_split(
            self.data, 
            train_size=train_size,
            random_state=random_state,
            stratify=self.data[target_column] if target_column in self.data.columns else None
        )
        
        # Second split: val and test
        val_ratio = val_size / (val_size + test_size)
        val_df, test_df = train_test_split(
            temp_df,
            train_size=val_ratio,
            random_state=random_state,
            stratify=temp_df[target_column] if target_column in temp_df.columns else None
        )
        
        print(f"✓ Data split completed")
        print(f"  Train set: {len(train_df)} rows ({train_size*100:.0f}%)")
        print(f"  Validation set: {len(val_df)} rows ({val_size*100:.0f}%)")
        print(f"  Test set: {len(test_df)} rows ({test_size*100:.0f}%)")
        
        return train_df, val_df, test_df
    
    def get_processed_data(self) -> pd.DataFrame:
        """
        Get the processed DataFrame
        
        Returns:
            Processed DataFrame
        """
        return self.data