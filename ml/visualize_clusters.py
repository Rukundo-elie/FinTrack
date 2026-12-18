
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA

project_folder = Path(__file__).resolve().parent.parent

# Load scaled features and cluster labels
features = pd.read_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv"
)

results = pd.read_csv(
    project_folder / "data" / "clustered_financial_data.csv"
)

# Reduce 11 features to 2 dimensions for visualization
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(features)

# Create visualization dataset
plot_data = pd.DataFrame({
    "Component 1": reduced_data[:, 0],
    "Component 2": reduced_data[:, 1],
    "Cluster": results["cluster"]
})

# Plot clusters
plt.figure(figsize=(9, 6))

for cluster in sorted(plot_data["Cluster"].unique()):
    cluster_data = plot_data[plot_data["Cluster"] == cluster]

    plt.scatter(
        cluster_data["Component 1"],
        cluster_data["Component 2"],
        label=f"Cluster {cluster}",
        alpha=0.6
    )

plt.title("FinTrack K-Means Clustering Visualization")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    project_folder / "data" / "kmeans_clusters.png"
)
plt.show()

print("Cluster visualization completed!")
