"""
Run complete data processing pipeline
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_pipeline import DataPipeline
from src.utils.helpers import load_config, setup_logging


def main():
    """Run the complete pipeline"""
    
    # Setup logging
    logger = setup_logging()
    logger.info("Starting data pipeline")
    
    # Load configuration
    config = load_config()
    
    # Initialize and run pipeline
    pipeline = DataPipeline(config)
    
    try:
        saved_files = pipeline.run_complete_pipeline()
        
        # Display summary
        print("\n" + "="*80)
        print("SUMMARY")
        print("="*80)
        print("\nProcessed files saved:")
        for dataset_type, filepath in saved_files.items():
            print(f"  {dataset_type.capitalize()}: {filepath}")
        
        print("\n✅ Pipeline executed successfully!")
        print("🎯 Ready for model training!")
        print("="*80)
        
        logger.info("Pipeline completed successfully")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()