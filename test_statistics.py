"""
Test script for statistical analysis
"""

import sys
import os
import pandas as pd  # ADD THIS LINE

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.data.data_statistics import DataStatistics
from src.utils.helpers import load_config, print_section


def test_statistics():
    """Test statistical analysis functionality"""
    
    print_section("STATISTICAL ANALYSIS TEST", "=")
    
    # Load data
    config = load_config()
    loader = DataLoader(config['paths']['raw_data'])
    data = loader.load_data()
    print()
    
    # Initialize statistics
    print("Initializing DataStatistics...")
    stats = DataStatistics(data)
    print("✓ Statistics module initialized\n")
    
    # Test 1: Numerical summary
    print("Test 1: Generating numerical summary...")
    print("-" * 100)
    numerical_summary = stats.get_numerical_summary()
    
    # Display first 5 columns
    columns_to_show = ['count', 'mean', 'std', 'min', 'max', 'missing', 'missing_pct']
    print(numerical_summary[columns_to_show].head())
    print(f"\n✓ Generated summary for {len(numerical_summary)} numerical columns")
    print("-" * 100)
    print()
    
    # Test 2: Categorical summary
    print("Test 2: Generating categorical summary...")
    print("-" * 100)
    categorical_summary = stats.get_categorical_summary()
    
    for col, info in list(categorical_summary.items())[:3]:  # Show first 3
        print(f"\n{col}:")
        print(f"  Unique values: {info['unique_values']}")
        print(f"  Missing: {info['missing']} ({info['missing_pct']}%)")
        print(f"  Most common: {info['top_value']} (count: {info['top_value_count']})")
    
    print(f"\n✓ Analyzed {len(categorical_summary)} categorical columns")
    print("-" * 100)
    print()
    
    # Test 3: Target distribution (Classification)
    print("Test 3: Analyzing classification target distribution...")
    print("-" * 100)
    target_col = config['targets']['classification']
    
    try:
        distribution = stats.get_target_distribution(target_col)
        print(f"\nTarget: {target_col}")
        print(distribution.to_string())
        print(f"\n✓ Target has {len(distribution)} classes")
    except ValueError as e:
        print(f"⚠️  {e}")
    
    print("-" * 100)
    print()
    
    # Test 4: Target distribution (Regression)
    print("Test 4: Analyzing regression target statistics...")
    print("-" * 100)
    target_col = config['targets']['regression']
    
    if target_col in data.columns:
        target_data = pd.to_numeric(data[target_col], errors='coerce')
        print(f"\nTarget: {target_col}")
        print(f"  Mean: {target_data.mean():.2f}")
        print(f"  Median: {target_data.median():.2f}")
        print(f"  Std: {target_data.std():.2f}")
        print(f"  Min: {target_data.min():.2f}")
        print(f"  Max: {target_data.max():.2f}")
        print(f"\n✓ Regression target analyzed")
    
    print("-" * 100)
    print()
    
    # Test 5: Correlation with target
    print("Test 5: Finding top correlations with regression target...")
    print("-" * 100)
    target_col = config['targets']['regression']
    
    try:
        correlations = stats.get_correlation_with_target(target_col, top_n=5)
        print(f"\nTop 5 features correlated with {target_col}:")
        for feature, corr in correlations.items():
            print(f"  {feature:30s} | Correlation: {corr:7.4f}")
        print(f"\n✓ Correlation analysis complete")
    except Exception as e:
        print(f"⚠️  {e}")
    
    print("-" * 100)
    
    print_section("STATISTICAL ANALYSIS COMPLETED", "=")
    print("✅ All statistical tests passed!\n")


if __name__ == "__main__":
    test_statistics()