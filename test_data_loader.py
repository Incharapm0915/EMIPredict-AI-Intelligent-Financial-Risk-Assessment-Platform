"""
Test script for data loading functionality
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.utils.helpers import load_config, print_section


def test_data_loading():
    """Test data loading functionality"""
    
    print_section("DATA LOADING TEST", "=")
    
    # Load configuration
    config = load_config()
    dataset_path = config['paths']['raw_data']
    
    # Initialize DataLoader
    print("Step 1: Initializing DataLoader...")
    loader = DataLoader(dataset_path)
    print("✓ DataLoader initialized\n")
    
    # Load data
    print("Step 2: Loading dataset...")
    try:
        data = loader.load_data()
        print()
    except FileNotFoundError as e:
        print(f"✗ Error: {e}")
        print("\n⚠️  Please ensure EMI_dataset.csv is in data/raw/ folder")
        return False
    
    # Get basic info
    print("Step 3: Getting basic information...")
    info = loader.get_basic_info()
    print(f"✓ Total Rows: {info['total_rows']:,}")
    print(f"✓ Total Columns: {info['total_columns']}")
    print(f"✓ Memory Usage: {info['memory_usage']}\n")
    
    # Check column types
    print("Step 4: Analyzing column types...")
    col_types = loader.get_column_types()
    print(f"✓ Numerical Columns: {col_types['total_numerical']}")
    print(f"✓ Categorical Columns: {col_types['total_categorical']}\n")
    
    # Check missing values
    print("Step 5: Checking missing values...")
    missing = loader.check_missing_values()
    if len(missing) == 0:
        print("✓ No missing values found!")
    else:
        print(f"⚠️  Found missing values in {len(missing)} columns:")
        print(missing.to_string(index=False))
    print()
    
    # Check duplicates
    print("Step 6: Checking duplicate rows...")
    duplicates = loader.check_duplicates()
    if duplicates == 0:
        print("✓ No duplicate rows found!")
    else:
        print(f"⚠️  Found {duplicates} duplicate rows")
    print()
    
    # Display sample
    print("Step 7: Displaying first 3 rows...")
    print("-" * 100)
    sample = loader.display_sample(3)
    print(sample.to_string())
    print("-" * 100)
    
    print_section("DATA LOADING TEST COMPLETED", "=")
    print("✅ All tests passed successfully!")
    print("🚀 Ready to proceed to data exploration\n")
    
    return True


if __name__ == "__main__":
    success = test_data_loading()
    if not success:
        print("\n❌ Test failed. Please fix the errors above.")