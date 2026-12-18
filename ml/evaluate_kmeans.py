
import pandas as pd
from pathlib import Path
from sklearn.metrics import silhouette_score

project_folder = Path(__file__).resolve().parent.parent

# Load scaled features
features = pd.read_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv"
)

# Load cluster assignments
results = pd.read_csv(
    project_folder / "data" / "clustered_financial_data.csv"
)

labels = results["cluster"]

# Calculate evaluation metrics
score = silhouette_score(features, labels)

cluster_counts = labels.value_counts().sort_index()

print("========== K-MEANS EVALUATION ==========")
print("Silhouette Score:", round(score, 4))

print("\nCluster distribution:")
for cluster, count in cluster_counts.items():
    percentage = (count / len(labels)) * 100
    print(f"Cluster {cluster}: {count} records ({percentage:.2f}%)")

print("\nK-Means evaluation completed!")
