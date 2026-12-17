
import pandas as pd
from pathlib import Path

# 1. Locate the dataset
project_folder = Path(__file__).resolve().parent.parent
csv_file = project_folder / "data" / "monthly_financial_data.csv"

# 2. Load the dataset
data = pd.read_csv(csv_file)

print("\n========== FINTRACK DATA VALIDATION ==========")

# 3. Check total records and users
print("\n1. RECORD AND USER CHECK")

print("Total records:", len(data))
print("Unique users:", data["user_id"].nunique())

records_per_user = data.groupby("user_id").size()

print("Minimum records per user:", records_per_user.min())
print("Maximum records per user:", records_per_user.max())

# 4. Check duplicate records
print("\n2. DUPLICATE CHECK")

duplicates = data.duplicated(
    subset=["user_id", "month_index"]
).sum()

print("Duplicate user-month records:", duplicates)

# 5. Check missing values
print("\n3. MISSING VALUE CHECK")

missing_values = data.isnull().sum().sum()

print("Total missing values:", missing_values)

# 6. Check negative financial values
print("\n4. NEGATIVE VALUE CHECK")

financial_columns = [
    "income",
    "total_expenses",
    "loan_repayment",
    "savings",
    "next_month_expenses"
]

negative_values = (data[financial_columns] < 0).sum()

print(negative_values)

# 7. Check whether expense categories add up
print("\n5. EXPENSE CATEGORY CHECK")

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

category_totals = data[categories].sum(axis=1)

incorrect_totals = (
    category_totals != data["total_expenses"]
).sum()

print("Incorrect expense totals:", incorrect_totals)

# 8. Check whether next-month targets are aligned
print("\n6. NEXT-MONTH TARGET CHECK")

data = data.sort_values(
    ["user_id", "month_index"]
)

expected_next_month = (
    data.groupby("user_id")["total_expenses"].shift(-1)
)

# The final record for each user has no following
# month in the saved dataset, so exclude those rows.
valid_targets = expected_next_month.notna()

incorrect_targets = (
    data.loc[valid_targets, "next_month_expenses"]
    != expected_next_month[valid_targets]
).sum()

print("Incorrect next-month targets:", incorrect_targets)

# 9. Final validation summary
print("\n========== VALIDATION SUMMARY ==========")

if (
    len(data) == 2400
    and data["user_id"].nunique() == 100
    and records_per_user.eq(24).all()
    and duplicates == 0
    and missing_values == 0
    and negative_values.sum() == 0
    and incorrect_totals == 0
    and incorrect_targets == 0
):
    print("SUCCESS: All dataset validation checks passed!")
else:
    print("WARNING: Some dataset validation checks failed.")

print("\nValidation completed.")
