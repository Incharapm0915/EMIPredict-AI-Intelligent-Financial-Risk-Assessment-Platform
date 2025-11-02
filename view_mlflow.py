"""
Launch MLflow UI to view experiments
"""

import os
import subprocess
import sys


def launch_mlflow_ui():
    """Launch MLflow UI in browser"""
    
    print("="*80)
    print("LAUNCHING MLFLOW UI")
    print("="*80)
    print()
    
    print("Starting MLflow server...")
    print("📊 MLflow UI will open at: http://localhost:5000")
    print()
    print("Press Ctrl+C to stop the server")
    print("="*80)
    print()
    
    try:
        subprocess.run(['mlflow', 'ui'], cwd=os.getcwd())
    except KeyboardInterrupt:
        print("\n\n✓ MLflow UI stopped")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nAlternatively, run this command manually:")
        print("  mlflow ui")


if __name__ == "__main__":
    launch_mlflow_ui()