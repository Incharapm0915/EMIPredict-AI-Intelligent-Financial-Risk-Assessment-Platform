"""
Statistical analysis module for data exploration
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class DataStatistics:
    """Class to generate statistical summaries"""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize DataStatistics
        
        Args:
            data: DataFrame to analyze
        """
        self.data = data
    
    def get_numerical_summary(self) -> pd.DataFrame:
        """
        Get statistical summary for numerical columns
        
        Returns:
            DataFrame with statistical measures
        """
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) == 0:
            return pd.DataFrame()
        
        summary = self.data[numerical_cols].describe().T
        
        # Add additional statistics
        summary['missing'] = self.data[numerical_cols].isnull().sum()
        summary['missing_pct'] = (summary['missing'] / len(self.data) * 100).round(2)
        summary['skewness'] = self.data[numerical_cols].skew().round(3)
        summary['kurtosis'] = self.data[numerical_cols].kurtosis().round(3)
        
        return summary
    
    def get_categorical_summary(self) -> Dict:
        """
        Get summary for categorical columns
        
        Returns:
            Dictionary with categorical column statistics
        """
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        
        summary = {}
        
        for col in categorical_cols:
            summary[col] = {
                'unique_values': self.data[col].nunique(),
                'missing': self.data[col].isnull().sum(),
                'missing_pct': round(self.data[col].isnull().sum() / len(self.data) * 100, 2),
                'top_value': self.data[col].mode()[0] if len(self.data[col].mode()) > 0 else None,
                'top_value_count': self.data[col].value_counts().iloc[0] if len(self.data[col]) > 0 else 0
            }
        
        return summary
    
    def get_target_distribution(self, target_column: str) -> pd.DataFrame:
        """
        Get distribution of target variable
        
        Args:
            target_column: Name of target column
            
        Returns:
            DataFrame with value counts and percentages
        """
        if target_column not in self.data.columns:
            raise ValueError(f"Column {target_column} not found")
        
        counts = self.data[target_column].value_counts()
        percentages = (self.data[target_column].value_counts(normalize=True) * 100).round(2)
        
        distribution = pd.DataFrame({
            'Count': counts,
            'Percentage': percentages
        })
        
        return distribution
    
    def get_correlation_with_target(self, target_column: str, top_n: int = 10) -> pd.Series:
        """
        Get correlation of numerical features with target
        
        Args:
            target_column: Name of target column
            top_n: Number of top correlations to return
            
        Returns:
            Series with correlations sorted by absolute value
        """
        if target_column not in self.data.columns:
            raise ValueError(f"Column {target_column} not found")
        
        # Convert target to numeric if needed
        target_data = pd.to_numeric(self.data[target_column], errors='coerce')
        
        # Get numerical columns
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        numerical_cols = [col for col in numerical_cols if col != target_column]
        
        correlations = {}
        for col in numerical_cols:
            col_data = pd.to_numeric(self.data[col], errors='coerce')
            corr = target_data.corr(col_data)
            if not np.isnan(corr):
                correlations[col] = corr
        
        corr_series = pd.Series(correlations).sort_values(ascending=False, key=abs)
        
        return corr_series.head(top_n)