"""
Test script for data validation
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.data.data_validator import DataValidator
from src.utils.helpers import load_config, print_section


def test_data_validation():
    """Test data validation functionality"""
    
    print_section("DATA VALIDATION TEST", "=")
    
    # Load data
    config = load_config()
    loader = DataLoader(config['paths']['raw_data'])
    data = loader.load_data()
    print()
    
    # Initialize validator
    print("Initializing DataValidator...")
    validator = DataValidator(data)
    print("✓ Validator initialized\n")
    
    # Test 1: Check required columns
    print("Test 1: Validating required columns...")
    required_cols = ['age', 'gender', 'monthly_salary', 'emi_eligibility', 'max_monthly_emi']
    result = validator.validate_column_exists(required_cols)
    print(f"Status: {'✓ PASS' if result['status'] else '✗ FAIL'}")
    print(f"Message: {result['message']}\n")
    
    # Test 2: Validate age range
    print("Test 2: Validating age range (25-60)...")
    result = validator.validate_numeric_range('age', 25, 60)
    print(f"Status: {'✓ PASS' if result['status'] else '✗ FAIL'}")
    print(f"Expected: {result['expected_range']}")
    print(f"Actual: {result['actual_range']}")
    print(f"Message: {result['message']}\n")
    
    # Test 3: Validate credit score range
    print("Test 3: Validating credit_score range (300-850)...")
    result = validator.validate_numeric_range('credit_score', 300, 850)
    print(f"Status: {'✓ PASS' if result['status'] else '✗ FAIL'}")
    print(f"Expected: {result['expected_range']}")
    print(f"Actual: {result['actual_range']}")
    print(f"Message: {result['message']}\n")
    
    # Test 4: Validate gender categories
    print("Test 4: Validating gender categories...")
    result = validator.validate_categorical_values('gender', ['Male', 'Female'])
    print(f"Status: {'✓ PASS' if result['status'] else '✗ FAIL'}")
    print(f"Found values: {result['found_values']}")
    print(f"Message: {result['message']}\n")
    
    # Test 5: Check for negative values
    print("Test 5: Checking for negative values in financial columns...")
    financial_cols = ['monthly_salary', 'bank_balance', 'credit_score']
    results = validator.validate_no_negatives(financial_cols)
    for col, res in results.items():
        status = '✓ PASS' if res['status'] else '✗ FAIL'
        print(f"  {col}: {status} - {res['message']}")
    print()
    
    # Test 6: Overall quality score
    print("Test 6: Calculating data quality score...")
    quality_score = validator.get_data_quality_score()
    print(f"✓ Data Quality Score: {quality_score}%")
    
    if quality_score >= 95:
        print("  Rating: Excellent! ⭐⭐⭐⭐⭐")
    elif quality_score >= 85:
        print("  Rating: Good! ⭐⭐⭐⭐")
    elif quality_score >= 75:
        print("  Rating: Fair ⭐⭐⭐")
    else:
        print("  Rating: Needs Improvement ⭐⭐")
    
    print_section("VALIDATION TEST COMPLETED", "=")
    print("✅ Data validation complete!\n")


if __name__ == "__main__":
    test_data_validation()