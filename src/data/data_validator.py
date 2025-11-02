"""
Data validation module
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class DataValidator:
    """Class to validate data quality and constraints"""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize DataValidator
        
        Args:
            data: DataFrame to validate
        """
        self.data = data
        self.validation_report = {}
    
    def validate_column_exists(self, columns: List[str]) -> Dict:
        """
        Check if required columns exist
        
        Args:
            columns: List of required column names
            
        Returns:
            Dictionary with validation results
        """
        existing_cols = set(self.data.columns)
        required_cols = set(columns)
        
        missing_cols = required_cols - existing_cols
        
        result = {
            'status': len(missing_cols) == 0,
            'missing_columns': list(missing_cols),
            'message': 'All columns present' if len(missing_cols) == 0 
                      else f'Missing columns: {missing_cols}'
        }
        
        return result
    
    def validate_numeric_range(self, column: str, min_val: float, max_val: float) -> Dict:
        """
        Validate if numeric column values are within expected range
        
        Args:
            column: Column name
            min_val: Minimum expected value
            max_val: Maximum expected value
            
        Returns:
            Dictionary with validation results
        """
        if column not in self.data.columns:
            return {'status': False, 'message': f'Column {column} not found'}
        
        # Convert to numeric, handling any string values
        col_data = pd.to_numeric(self.data[column], errors='coerce').dropna()
        
        if len(col_data) == 0:
            return {'status': False, 'message': f'Column {column} has no valid numeric values'}
        
        out_of_range = col_data[(col_data < min_val) | (col_data > max_val)]
        
        result = {
            'status': len(out_of_range) == 0,
            'column': column,
            'expected_range': f'{min_val} - {max_val}',
            'actual_range': f'{col_data.min():.2f} - {col_data.max():.2f}',
            'out_of_range_count': len(out_of_range),
            'message': 'Values within range' if len(out_of_range) == 0 
                      else f'{len(out_of_range)} values out of range'
        }
        
        return result
    
    def validate_categorical_values(self, column: str, expected_values: List) -> Dict:
        """
        Validate if categorical column has only expected values
        
        Args:
            column: Column name
            expected_values: List of expected category values
            
        Returns:
            Dictionary with validation results
        """
        if column not in self.data.columns:
            return {'status': False, 'message': f'Column {column} not found'}
        
        unique_values = set(self.data[column].dropna().unique())
        expected_set = set(expected_values)
        
        unexpected = unique_values - expected_set
        
        result = {
            'status': len(unexpected) == 0,
            'column': column,
            'expected_values': expected_values,
            'found_values': list(unique_values),
            'unexpected_values': list(unexpected),
            'message': 'All values valid' if len(unexpected) == 0 
                      else f'Unexpected values: {unexpected}'
        }
        
        return result
    
    def validate_no_negatives(self, columns: List[str]) -> Dict:
        """
        Check if specified columns have no negative values
        
        Args:
            columns: List of column names to check
            
        Returns:
            Dictionary with validation results
        """
        results = {}
        
        for col in columns:
            if col in self.data.columns:
                # Convert to numeric, handling any string values
                col_data = pd.to_numeric(self.data[col], errors='coerce')
                negative_count = (col_data < 0).sum()
                
                results[col] = {
                    'status': negative_count == 0,
                    'negative_count': int(negative_count),
                    'message': 'No negatives' if negative_count == 0 
                              else f'{negative_count} negative values found'
                }
        
        return results
    
    def get_data_quality_score(self) -> float:
        """
        Calculate overall data quality score (0-100)
        
        Returns:
            Quality score percentage
        """
        total_cells = self.data.size
        missing_cells = self.data.isnull().sum().sum()
        duplicate_rows = self.data.duplicated().sum()
        
        # Calculate score
        completeness = ((total_cells - missing_cells) / total_cells) * 100
        uniqueness = ((len(self.data) - duplicate_rows) / len(self.data)) * 100
        
        quality_score = (completeness + uniqueness) / 2
        
        return round(quality_score, 2)
