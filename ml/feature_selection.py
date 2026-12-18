
import pandas as pd
from pathlib import Path

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load engineered dataset
csv_file = project_folder / "data" / "engineered_financial_data.csv"
data = pd.read_csv(csv_file)

# 3. Select features for Linear Regression
regression_features = [
    "user_id",
    "month_index",
    "income",
    "total_expenses",
    "loan_repayment",
    "savings"
]

target = "next_month_expenses"

regression_data = data[regression_features + [target]].copy()

# 4. Select features for K-Means clustering
clustering_features = [
    "expense_to_income_ratio",
    "savings_rate",
    "loan_repayment_ratio",
    "food_ratio",
    "transport_ratio",
    "housing_ratio",
    "education_ratio",
    "healthcare_ratio",
    "entertainment_ratio",
    "utilities_ratio",
    "other_expenses_ratio"
]

clustering_data = data[clustering_features].copy()

# 5. Display selected features
print("\n========== LINEAR REGRESSION DATA ==========")
print(regression_data.head().to_string())
print("Shape:", regression_data.shape)

print("\n========== K-MEANS DATA ==========")
print(clustering_data.head().round(3).to_string())
print("Shape:", clustering_data.shape)

# 6. Save the selected datasets
regression_file = project_folder / "data" / "regression_dataset.csv"
clustering_file = project_folder / "data" / "clustering_dataset.csv"

regression_data.to_csv(regression_file, index=False)
clustering_data.to_csv(clustering_file, index=False)

print("\nBoth selected datasets saved successfully!")
