
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the scaled clustering dataset
csv_file = project_folder / "data" / "scaled_clustering_dataset.csv"
data = pd.read_csv(csv_file)

# 3. Store inertia values
inertia_values = []

# 4. Test different numbers of clusters
for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(data)

    inertia_values.append(kmeans.inertia_)

    print(f"K = {k}, Inertia = {kmeans.inertia_:.2f}")

# 5. Plot the Elbow graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, 11),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method for FinTrack")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(range(1, 11))
plt.grid(True)
plt.tight_layout()
plt.show()

print("\nElbow Method analysis completed!")
