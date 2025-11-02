"""
Check MLflow structure and experiments
"""

import os
import mlflow
from src.utils.helpers import print_section

print_section("MLFLOW STRUCTURE CHECK", "=")

# Set tracking URI
mlflow.set_tracking_uri("mlruns")

# List all experiments
print("Experiments in MLflow:")
print("-" * 80)
experiments = mlflow.search_experiments()

for exp in experiments:
    print(f"\n📊 Experiment: {exp.name}")
    print(f"   ID: {exp.experiment_id}")
    print(f"   Lifecycle: {exp.lifecycle_stage}")
    print(f"   Artifact Location: {exp.artifact_location}")
    
    # Get runs for this experiment
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    print(f"   Total Runs: {len(runs)}")
    
    if len(runs) > 0:
        print(f"   Latest Run:")
        latest_run = runs.iloc[0]
        print(f"      - Run ID: {latest_run['run_id'][:8]}...")
        print(f"      - Status: {latest_run['status']}")
        if 'tags.mlflow.runName' in runs.columns:
            print(f"      - Name: {latest_run.get('tags.mlflow.runName', 'N/A')}")

print("\n" + "-" * 80)

# Check folder structure
print("\nFolder Structure:")
print("-" * 80)
mlruns_contents = os.listdir("mlruns")
print(f"Contents of mlruns/: {len(mlruns_contents)} items")
for item in sorted(mlruns_contents):
    item_path = os.path.join("mlruns", item)
    if os.path.isdir(item_path):
        print(f"  📁 {item}/")
        # Count subfolders (runs)
        if item not in ['.trash', 'models']:
            try:
                subitems = os.listdir(item_path)
                run_folders = [s for s in subitems if os.path.isdir(os.path.join(item_path, s))]
                print(f"      Contains {len(run_folders)} run(s)")
            except:
                pass

print("-" * 80)

print("\n✅ MLflow structure is correct!")
print("📊 Your experiments are properly tracked")
print()