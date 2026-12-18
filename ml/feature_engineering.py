
import pandas as pd
from pathlib import Path

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the original dataset
csv_file = project_folder / "data" / "monthly_financial_data.csv"
data = pd.read_csv(csv_file)

# 3. Calculate financial ratios

# Expenses compared to income
data["expense_to_income_ratio"] = (
    data["total_expenses"] / data["income"]
)

# Savings compared to income
data["savings_rate"] = (
    data["savings"] / data["income"]
)

# Loan repayment compared to income
data["loan_repayment_ratio"] = (
    data["loan_repayment"] / data["income"]
)

# 4. Calculate spending percentages by category
categories = [
    "food",
    "transport",
    "housing",
    "education",
    "healthcare",
    "entertainment",
    "utilities",
    "other_expenses"
]

for category in categories:
    data[category + "_ratio"] = (
        data[category] / data["total_expenses"]
    )

# 5. Display newly created features
new_features = [
    "expense_to_income_ratio",
    "savings_rate",
    "loan_repayment_ratio"
] + [category + "_ratio" for category in categories]

print("\n========== NEW ENGINEERED FEATURES ==========")
print(data[new_features].head().round(3).to_string())

# 6. Save the engineered dataset
output_file = project_folder / "data" / "engineered_financial_data.csv"

data.to_csv(output_file, index=False)

print("\nEngineered dataset saved successfully!")
print("Total rows:", data.shape[0])
print("Total columns:", data.shape[1])
print("Saved at:", output_file)
