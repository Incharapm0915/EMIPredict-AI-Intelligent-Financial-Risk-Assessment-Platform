"""
Quick script to check data types in the dataset
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_loader import DataLoader
from src.utils.helpers import load_config, print_section

config = load_config()
loader = DataLoader(config['paths']['raw_data'])
data = loader.load_data()

print_section("DATA TYPES ANALYSIS", "=")

print("Column Data Types:")
print("-" * 60)
for col in data.columns:
    dtype = data[col].dtype
    sample = data[col].iloc[0] if len(data) > 0 else None
    print(f"{col:30s} | {str(dtype):15s} | Sample: {sample}")

print("\n" + "="*60)
print("\nColumns by Type:")
print("-" * 60)

numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
object_cols = data.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumeric columns ({len(numeric_cols)}):")
for col in numeric_cols[:5]:  # Show first 5
    print(f"  - {col}")
if len(numeric_cols) > 5:
    print(f"  ... and {len(numeric_cols) - 5} more")

print(f"\nObject/String columns ({len(object_cols)}):")
for col in object_cols[:5]:  # Show first 5
    print(f"  - {col}")
if len(object_cols) > 5:
    print(f"  ... and {len(object_cols) - 5} more")

print("\n" + "="*60)