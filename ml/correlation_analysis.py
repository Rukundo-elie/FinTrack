
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load dataset
csv_file = project_folder / "data" / "monthly_financial_data.csv"
data = pd.read_csv(csv_file)

# 3. Select numerical financial columns
financial_data = data.drop(columns=["user_id"])

# 4. Calculate correlations
correlation_matrix = financial_data.corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(2).to_string())

# 5. Visualize correlations
plt.figure(figsize=(12, 9))

plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns
)

plt.title("FinTrack Financial Data Correlation Matrix")
plt.tight_layout()
plt.show()
