"""
Test script for feature engineering
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.utils.helpers import load_config, print_section


def test_feature_engineering():
    """Test feature engineering functionality"""
    
    print_section("FEATURE ENGINEERING TEST", "=")
    
    # Load and preprocess data
    config = load_config()
    loader = DataLoader(config['paths']['raw_data'])
    data = loader.load_data()
    
    # Basic preprocessing
    preprocessor = DataPreprocessor(data)
    preprocessor.remove_duplicates()
    preprocessor.handle_missing_values(strategy='drop')
    clean_data = preprocessor.get_processed_data()
    print()
    
    # Initialize feature engineer
    print("Initializing FeatureEngineer...")
    engineer = FeatureEngineer(clean_data)
    print(f"✓ Feature engineer initialized")
    print(f"  Starting features: {clean_data.shape[1]}\n")
    
    # Test 1: Create financial ratios
    print("Test 1: Creating financial ratio features...")
    print("-" * 80)
    engineer.create_financial_ratios()
    print("-" * 80)
    print()
    
    # Test 2: Create affordability features
    print("Test 2: Creating affordability features...")
    print("-" * 80)
    engineer.create_affordability_features()
    print("-" * 80)
    print()
    
    # Test 3: Create demographic features
    print("Test 3: Creating demographic features...")
    print("-" * 80)
    engineer.create_demographic_features()
    print("-" * 80)
    print()
    
    # Test 4: Encode categorical features
    print("Test 4: Encoding categorical features...")
    print("-" * 80)
    categorical_cols = ['gender', 'marital_status', 'education', 'employment_type']
    engineer.encode_categorical_features(categorical_cols)
    print("-" * 80)
    print()
    
    # Test 5: Scale numerical features
    print("Test 5: Scaling numerical features...")
    print("-" * 80)
    numerical_cols = ['age', 'monthly_salary', 'credit_score', 'bank_balance']
    engineer.scale_numerical_features(numerical_cols)
    print("-" * 80)
    print()
    
    # Summary
    print("Summary of created features:")
    print("-" * 80)
    feature_names = engineer.get_feature_names()
    
    for category, features in feature_names.items():
        if features:
            print(f"\n{category.replace('_', ' ').title()}: {len(features)}")
            for feat in features[:3]:  # Show first 3
                print(f"  - {feat}")
            if len(features) > 3:
                print(f"  ... and {len(features) - 3} more")
    
    engineered_data = engineer.get_engineered_data()
    print(f"\n✓ Total features now: {engineered_data.shape[1]}")
    print(f"✓ New features created: {engineered_data.shape[1] - clean_data.shape[1]}")
    print("-" * 80)
    
    print_section("FEATURE ENGINEERING COMPLETED", "=")
    print("✅ All feature engineering tests passed!\n")
    
    return engineered_data


if __name__ == "__main__":
    engineered_data = test_feature_engineering()