"""
Quick script to check config.yaml structure
"""
import yaml

try:
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)
    
    print("✓ YAML file loaded successfully!\n")
    print("Configuration structure:")
    print("-" * 50)
    
    for key in config.keys():
        print(f"✓ {key}")
        if isinstance(config[key], dict):
            for subkey in config[key].keys():
                print(f"  └─ {subkey}")
    
    print("\n" + "=" * 50)
    print("Checking required keys...")
    print("=" * 50)
    
    # Check required keys
    required_keys = ['project', 'paths', 'data_split', 'targets']
    
    for key in required_keys:
        if key in config:
            print(f"✓ '{key}' key found")
        else:
            print(f"✗ '{key}' key MISSING")
    
    # Check nested keys
    if 'project' in config:
        if 'name' in config['project']:
            print(f"✓ project.name = {config['project']['name']}")
        if 'version' in config['project']:
            print(f"✓ project.version = {config['project']['version']}")
    
    print("\n🎉 Config file is properly formatted!")

except FileNotFoundError:
    print("✗ config.yaml file not found!")
except yaml.YAMLError as e:
    print(f"✗ YAML parsing error: {e}")
except Exception as e:
    print(f"✗ Unexpected error: {e}")