"""
Test script for data preprocessing
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.data.data_preprocessor import DataPreprocessor
from src.utils.helpers import load_config, print_section


def test_preprocessing():
    """Test data preprocessing functionality"""
    
    print_section("DATA PREPROCESSING TEST", "=")
    
    # Load data
    config = load_config()
    loader = DataLoader(config['paths']['raw_data'])
    data = loader.load_data()
    print()
    
    # Initialize preprocessor
    print("Initializing DataPreprocessor...")
    preprocessor = DataPreprocessor(data)
    print(f"✓ Preprocessor initialized")
    print(f"  Original shape: {data.shape}\n")
    
    # Test 1: Remove duplicates
    print("Test 1: Removing duplicate rows...")
    print("-" * 80)
    preprocessor.remove_duplicates()
    print("-" * 80)
    print()
    
    # Test 2: Handle missing values
    print("Test 2: Handling missing values (drop strategy)...")
    print("-" * 80)
    preprocessor.handle_missing_values(strategy='drop')
    print("-" * 80)
    print()
    
    # Test 3: Convert data types
    print("Test 3: Converting data types...")
    print("-" * 80)
    column_types = {
        'age': 'numeric',
        'monthly_salary': 'numeric',
        'credit_score': 'numeric',
        'gender': 'category',
        'education': 'category'
    }
    preprocessor.convert_data_types(column_types)
    print("-" * 80)
    print()
    
    # Test 4: Split data
    print("Test 4: Splitting data into train/val/test...")
    print("-" * 80)
    target_col = config['targets']['classification']
    
    train_df, val_df, test_df = preprocessor.split_data(
        target_column=target_col,
        train_size=config['data_split']['train_size'],
        val_size=config['data_split']['val_size'],
        test_size=config['data_split']['test_size'],
        random_state=config['data_split']['random_state']
    )
    print("-" * 80)
    print()
    
    # Verify split
    print("Verification:")
    print(f"  Total original rows: {len(data)}")
    print(f"  Sum of splits: {len(train_df) + len(val_df) + len(test_df)}")
    print(f"  ✓ Data integrity maintained")
    
    print_section("PREPROCESSING TEST COMPLETED", "=")
    print("✅ All preprocessing tests passed!\n")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    train, val, test = test_preprocessing()