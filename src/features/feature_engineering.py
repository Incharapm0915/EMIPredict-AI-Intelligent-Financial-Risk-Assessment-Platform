"""
Feature engineering module
"""

import pandas as pd
import numpy as np
from typing import List
from sklearn.preprocessing import LabelEncoder, StandardScaler


class FeatureEngineer:
    """Class to create and transform features"""
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize FeatureEngineer
        
        Args:
            data: DataFrame to engineer features from
        """
        self.data = data.copy()
        self.label_encoders = {}
        self.scaler = None
    
    def create_financial_ratios(self) -> pd.DataFrame:
        """
        Create financial ratio features
        
        Returns:
            DataFrame with new ratio features
        """
        print("Creating financial ratio features...")
        
        # Convert to numeric
        salary = pd.to_numeric(self.data['monthly_salary'], errors='coerce')
        rent = pd.to_numeric(self.data['monthly_rent'], errors='coerce')
        current_emi = pd.to_numeric(self.data['current_emi_amount'], errors='coerce')
        
        # Calculate total monthly expenses
        expenses_cols = ['school_fees', 'college_fees', 'travel_expenses', 
                        'groceries_utilities', 'other_monthly_expenses']
        
        total_expenses = pd.Series(0, index=self.data.index)
        for col in expenses_cols:
            if col in self.data.columns:
                total_expenses += pd.to_numeric(self.data[col], errors='coerce').fillna(0)
        
        # Create ratio features
        self.data['expense_to_income_ratio'] = (total_expenses / salary).fillna(0)
        self.data['rent_to_income_ratio'] = (rent / salary).fillna(0)
        self.data['emi_to_income_ratio'] = (current_emi / salary).fillna(0)
        self.data['total_obligations_ratio'] = ((current_emi + total_expenses + rent) / salary).fillna(0)
        
        print("✓ Created 4 financial ratio features")
        
        return self.data
    
    def create_affordability_features(self) -> pd.DataFrame:
        """
        Create affordability-related features
        
        Returns:
            DataFrame with affordability features
        """
        print("Creating affordability features...")
        
        salary = pd.to_numeric(self.data['monthly_salary'], errors='coerce')
        bank_balance = pd.to_numeric(self.data['bank_balance'], errors='coerce')
        emergency_fund = pd.to_numeric(self.data['emergency_fund'], errors='coerce')
        requested_amount = pd.to_numeric(self.data['requested_amount'], errors='coerce')
        
        # Disposable income (after current EMI and basic expenses)
        current_emi = pd.to_numeric(self.data['current_emi_amount'], errors='coerce')
        rent = pd.to_numeric(self.data['monthly_rent'], errors='coerce')
        
        self.data['disposable_income'] = (salary - current_emi - rent).fillna(0)
        self.data['total_savings'] = (bank_balance + emergency_fund).fillna(0)
        self.data['savings_to_loan_ratio'] = (self.data['total_savings'] / requested_amount).fillna(0)
        
        print("✓ Created 3 affordability features")
        
        return self.data
    
    def create_demographic_features(self) -> pd.DataFrame:
        """
        Create demographic-related features
        
        Returns:
            DataFrame with demographic features
        """
        print("Creating demographic features...")
        
        dependents = pd.to_numeric(self.data['dependents'], errors='coerce')
        family_size = pd.to_numeric(self.data['family_size'], errors='coerce')
        
        # Dependency ratio
        self.data['dependency_ratio'] = (dependents / family_size).fillna(0)
        
        # Age groups
        age = pd.to_numeric(self.data['age'], errors='coerce')
        self.data['age_group'] = pd.cut(age, bins=[0, 30, 40, 50, 100], 
                                        labels=['Young', 'Middle', 'Senior', 'Elder'])
        
        print("✓ Created 2 demographic features")
        
        return self.data
    
    def encode_categorical_features(self, columns: List[str]) -> pd.DataFrame:
        """
        Encode categorical features using Label Encoding
        
        Args:
            columns: List of categorical columns to encode
        
        Returns:
            DataFrame with encoded features
        """
        print(f"Encoding {len(columns)} categorical features...")
        
        for col in columns:
            if col in self.data.columns:
                le = LabelEncoder()
                # Handle missing values
                self.data[col] = self.data[col].fillna('Unknown')
                self.data[f'{col}_encoded'] = le.fit_transform(self.data[col].astype(str))
                self.label_encoders[col] = le
                print(f"  ✓ Encoded {col}")
        
        return self.data
    
    def scale_numerical_features(self, columns: List[str]) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler
        
        Args:
            columns: List of numerical columns to scale
        
        Returns:
            DataFrame with scaled features
        """
        print(f"Scaling {len(columns)} numerical features...")
        
        # Select only columns that exist
        existing_cols = [col for col in columns if col in self.data.columns]
        
        if len(existing_cols) == 0:
            print("⚠️  No columns to scale")
            return self.data
        
        # Convert to numeric
        for col in existing_cols:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
        
        # Fill NaN with median
        self.data[existing_cols] = self.data[existing_cols].fillna(
            self.data[existing_cols].median()
        )
        
        # Scale
        self.scaler = StandardScaler()
        scaled_data = self.scaler.fit_transform(self.data[existing_cols])
        
        # Create new columns with _scaled suffix
        for i, col in enumerate(existing_cols):
            self.data[f'{col}_scaled'] = scaled_data[:, i]
        
        print(f"✓ Scaled {len(existing_cols)} features")
        
        return self.data
    
    def get_feature_names(self) -> dict:
        """
        Get list of created feature names by category
        
        Returns:
            Dictionary with feature categories
        """
        all_columns = set(self.data.columns)
        
        ratio_features = [col for col in all_columns if 'ratio' in col.lower()]
        encoded_features = [col for col in all_columns if '_encoded' in col]
        scaled_features = [col for col in all_columns if '_scaled' in col]
        derived_features = [col for col in all_columns if col in [
            'disposable_income', 'total_savings', 'dependency_ratio', 'age_group'
        ]]
        
        return {
            'ratio_features': ratio_features,
            'encoded_features': encoded_features,
            'scaled_features': scaled_features,
            'derived_features': derived_features
        }
    
    def get_engineered_data(self) -> pd.DataFrame:
        """
        Get the DataFrame with engineered features
        
        Returns:
            DataFrame with all features
        """
        return self.data