
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

data = pd.read_csv(
    project_folder / "data" / "clustered_financial_data.csv"
)

# Financial characteristics to compare
columns = [
    "income",
    "total_expenses",
    "savings",
    "loan_repayment",
    "expense_to_income_ratio",
    "savings_rate",
    "loan_repayment_ratio"
]

# Calculate average financial characteristics per cluster
cluster_summary = data.groupby("cluster")[columns].mean().round(2)

print("========== FINANCIAL CLUSTER ANALYSIS ==========")

print("\nAverage financial characteristics:")
print(cluster_summary)

print("\nNumber of records in each cluster:")
print(data["cluster"].value_counts().sort_index())

print("\nCluster analysis completed!")
