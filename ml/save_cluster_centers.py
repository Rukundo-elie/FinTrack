
import pandas as pd
import joblib
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

# Load trained K-Means model
model = joblib.load(
    project_folder / "ml" / "kmeans_model.pkl"
)

# Load feature names
features = pd.read_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv"
)

# Create a table of cluster centres
centers = pd.DataFrame(
    model.cluster_centers_,
    columns=features.columns
)

centers.index.name = "cluster"

# Save cluster centres
centers.to_csv(
    project_folder / "data" / "cluster_centers.csv"
)

print("========== CLUSTER CENTRES ==========")
print(centers.round(3))

print("\nCluster centres saved successfully!")
