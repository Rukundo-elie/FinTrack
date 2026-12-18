
import pandas as pd
import joblib
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the scaled clustering dataset
data = pd.read_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv"
)

# 3. Create the K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# 4. Train the model and assign cluster labels
cluster_labels = kmeans.fit_predict(data)

# 5. Calculate silhouette score
score = silhouette_score(data, cluster_labels)

# 6. Attach cluster labels to the original records
original_data = pd.read_csv(
    project_folder / "data" / "engineered_financial_data.csv"
)

original_data["cluster"] = cluster_labels

# 7. Save the results
original_data.to_csv(
    project_folder / "data" / "clustered_financial_data.csv",
    index=False
)

# 8. Save the trained model
joblib.dump(
    kmeans,
    project_folder / "ml" / "kmeans_model.pkl"
)

# 9. Display results
print("========== K-MEANS TRAINING RESULTS ==========")
print("Number of records:", len(data))
print("Number of clusters:", kmeans.n_clusters)
print("Silhouette Score:", round(score, 4))

print("\nRecords in each cluster:")
print(original_data["cluster"].value_counts().sort_index())

print("\nK-Means training completed successfully!")
