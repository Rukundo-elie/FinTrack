
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Locate the main FinTrack project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Create the data folder if it does not exist
data_folder = project_folder / "data"
data_folder.mkdir(exist_ok=True)

# 3. Set the output CSV file
output_file = data_folder / "monthly_financial_data.csv"

# 4. Create a random generator
# Using a fixed seed makes our dataset reproducible.
rng = np.random.default_rng(42)

# 5. Define the number of users and months
number_of_users = 100
months_to_keep = 24
months_to_simulate = months_to_keep + 1

# 6. Define expense categories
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

all_records = []

# 7. Generate financial records for each user
for user_number in range(1, number_of_users + 1):

    user_id = f"U{user_number:03d}"

    # Each user starts with a different income
    base_income = rng.integers(120000, 650001)

    # Each user has a different spending behaviour
    spending_ratio = rng.uniform(0.45, 0.85)

    # Expense proportions for this user
    category_shares = rng.dirichlet(np.ones(len(categories)) * 2)

    # Store this user's monthly records
    user_months = []

    for month in range(1, months_to_simulate + 1):

        # Income changes gradually with random variation
        growth = 1 + (0.002 * (month - 1))
        income = base_income * growth * rng.normal(1, 0.04)
        income = max(50000, round(income))

        # Total expenses depend partly on income
        monthly_ratio = spending_ratio + rng.normal(0, 0.04)
        monthly_ratio = np.clip(monthly_ratio, 0.30, 0.95)

        total_expenses = round(income * monthly_ratio)

        # Divide expenses among the categories
        category_amounts = rng.multinomial(
            total_expenses,
            category_shares
        )

        # Loan repayment is separate from ordinary expenses
        loan_repayment = round(
            income * rng.uniform(0, 0.12)
        )

        # Savings are a portion of the money remaining
        remaining_money = max(
            0,
            income - total_expenses - loan_repayment
        )

        savings = round(
            remaining_money * rng.uniform(0.40, 0.90)
        )

        # Prepare one monthly record
        record = {
            "user_id": user_id,
            "month_index": month,
            "income": income,
            "total_expenses": total_expenses,
            "loan_repayment": loan_repayment,
            "savings": savings
        }

        # Add each expense category
        for category, amount in zip(categories, category_amounts):
            record[category] = int(amount)

        user_months.append(record)

    # 8. Add next month's actual expenses as the prediction target
    for index in range(months_to_keep):

        current_record = user_months[index].copy()

        next_record = user_months[index + 1]

        current_record["next_month_expenses"] = (
            next_record["total_expenses"]
        )

        all_records.append(current_record)

# 9. Convert all records into a Pandas DataFrame
data = pd.DataFrame(all_records)

# 10. Save the dataset as a CSV file
data.to_csv(output_file, index=False)

# 11. Display information about the generated dataset
print("\n========== FINTRACK DATASET GENERATED ==========")

print("Total records:", len(data))
print("Number of users:", data["user_id"].nunique())
print("Months per user:", months_to_keep)

print("\nFirst five records:")
print(data.head())

print("\nDataset information:")
data.info()

print("\nMissing values:")
print(data.isnull().sum())

print("\nDataset saved successfully to:")
print(output_file)
