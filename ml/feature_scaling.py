
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

project_folder = Path(__file__).resolve().parent.parent

# Load clustering dataset
data = pd.read_csv(
    project_folder / "data" / "clustering_dataset.csv"
)

# Create and fit scaler
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Save scaled dataset
scaled_df = pd.DataFrame(
    scaled_data,
    columns=data.columns
)

scaled_df.to_csv(
    project_folder / "data" / "scaled_clustering_dataset.csv",
    index=False
)

# Save scaler for future predictions
joblib.dump(
    scaler,
    project_folder / "ml" / "clustering_scaler.pkl"
)

print("Feature scaling completed!")
print("Scaler saved successfully!")
print("Number of features:", len(data.columns))
