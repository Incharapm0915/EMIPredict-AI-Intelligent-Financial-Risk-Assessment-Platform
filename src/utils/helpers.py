"""
Utility functions for EMIPredict AI project
"""

import os
import yaml
import logging
from datetime import datetime
from typing import Dict, Any


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Dictionary containing configuration
    """
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found at {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Error parsing YAML file: {e}")


def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """
    Setup logging configuration
    
    Args:
        log_dir: Directory to store log files
        
    Returns:
        Configured logger instance
    """
    # Create logs directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)
    
    # Create log filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"emipredict_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger('EMIPredict')
    logger.info("Logging initialized")
    
    return logger


def create_directory(directory_path: str) -> None:
    """
    Create directory if it doesn't exist
    
    Args:
        directory_path: Path to directory
    """
    os.makedirs(directory_path, exist_ok=True)
    print(f"✓ Directory created/verified: {directory_path}")


def save_metadata(filepath: str, metadata: Dict[str, Any]) -> None:
    """
    Save metadata to YAML file
    
    Args:
        filepath: Path to save metadata
        metadata: Dictionary containing metadata
    """
    with open(filepath, 'w') as file:
        yaml.dump(metadata, file, default_flow_style=False)
    print(f"✓ Metadata saved to: {filepath}")


def print_section(title: str, char: str = "=") -> None:
    """
    Print a formatted section header
    
    Args:
        title: Section title
        char: Character to use for line
    """
    line = char * 60
    print(f"\n{line}")
    print(f"{title.center(60)}")
    print(f"{line}\n")