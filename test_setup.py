"""
Test script to verify project setup
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.helpers import (
    load_config, 
    setup_logging, 
    create_directory,
    print_section
)


def test_setup():
    """Test the project setup"""
    
    print_section("TESTING PROJECT SETUP", "=")
    
    # Test 1: Load configuration
    print("Test 1: Loading configuration...")
    try:
        config = load_config("config.yaml")
        print(f"✓ Config loaded successfully")
        print(f"  Project name: {config['project']['name']}")
        print(f"  Version: {config['project']['version']}")
    except Exception as e:
        print(f"✗ Error loading config: {e}")
        return False
    
    # Test 2: Setup logging
    print("\nTest 2: Setting up logging...")
    try:
        logger = setup_logging()
        logger.info("Test log message")
        print("✓ Logging setup successful")
    except Exception as e:
        print(f"✗ Error setting up logging: {e}")
        return False
    
    # Test 3: Directory creation
    print("\nTest 3: Creating directories...")
    try:
        create_directory("data/raw")
        create_directory("data/processed")
        create_directory("models/classification")
        create_directory("models/regression")
        print("✓ All directories verified")
    except Exception as e:
        print(f"✗ Error creating directories: {e}")
        return False
    
    # Test 4: Check for dataset
    print("\nTest 4: Checking for dataset...")
    dataset_path = config['paths']['raw_data']
    if os.path.exists(dataset_path):
        print(f"✓ Dataset found at: {dataset_path}")
    else:
        print(f"⚠ Dataset not found at: {dataset_path}")
        print("  Please place EMI_dataset.csv in data/raw/ folder")
    
    print_section("SETUP TEST COMPLETED", "=")
    return True


if __name__ == "__main__":
    success = test_setup()
    if success:
        print("\n🎉 Project setup is ready!")
        print("📁 Place your EMI_dataset.csv in data/raw/ folder")
        print("🚀 Ready to proceed to data loading step")
    else:
        print("\n❌ Setup test failed. Please fix the errors above.")