
import pandas as pd
from pathlib import Path
from sklearn.metrics import silhouette_score

project_folder = Path(__file__).resolve().parent.parent

features = pd.read_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv"
)

results = pd.read_csv(
    project_folder / "data" / "clustered_financial_data.csv"
)

labels = results["cluster"]

score = silhouette_score(features, labels)

summary = results.groupby("cluster").agg(
    records=("cluster", "count"),
    average_income=("income", "mean"),
    average_expenses=("total_expenses", "mean"),
    average_savings=("savings", "mean")
).round(2)

summary["silhouette_score"] = round(score, 4)

summary.to_csv(
    project_folder / "data" / "kmeans_summary.csv"
)

print("K-Means summary saved successfully!")
print(summary)
