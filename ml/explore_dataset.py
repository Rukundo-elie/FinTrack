
import pandas as pd
from pathlib import Path

# 1. Locate the FinTrack project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Locate the dataset
csv_file = project_folder / "data" / "monthly_financial_data.csv"

# 3. Load the dataset
data = pd.read_csv(csv_file)

# 4. Display the dataset size
print("\n========== DATASET SIZE ==========")
print("Number of rows:", data.shape[0])
print("Number of columns:", data.shape[1])

# 5. Display the first five records
print("\n========== FIRST FIVE RECORDS ==========")
print(data.head())

# 6. Display the last five records
print("\n========== LAST FIVE RECORDS ==========")
print(data.tail())

# 7. Display column names
print("\n========== DATASET COLUMNS ==========")
print(data.columns.tolist())

# 8. Display data types
print("\n========== DATA TYPES ==========")
print(data.dtypes)

# 9. Display descriptive statistics
print("\n========== DESCRIPTIVE STATISTICS ==========")
print(data.describe())


# 10. Display important financial statistics

important_columns = [
    "income",
    "total_expenses",
    "loan_repayment",
    "savings",
    "next_month_expenses"
]

print("\n========== IMPORTANT FINANCIAL STATISTICS ==========")

print(data[important_columns].describe().round(2).to_string())
