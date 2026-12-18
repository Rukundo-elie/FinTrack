
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the dataset
csv_file = project_folder / "data" / "monthly_financial_data.csv"
data = pd.read_csv(csv_file)

# 3. Income distribution
plt.figure(figsize=(8, 5))
plt.hist(data["income"], bins=20, edgecolor="black")
plt.title("Distribution of Monthly Income")
plt.xlabel("Income (RWF)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# 4. Total expenses distribution
plt.figure(figsize=(8, 5))
plt.hist(data["total_expenses"], bins=20, edgecolor="black")
plt.title("Distribution of Monthly Expenses")
plt.xlabel("Total Expenses (RWF)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

# 5. Income versus expenses
plt.figure(figsize=(8, 5))
plt.scatter(data["income"], data["total_expenses"], alpha=0.5)
plt.title("Monthly Income vs Total Expenses")
plt.xlabel("Income (RWF)")
plt.ylabel("Total Expenses (RWF)")
plt.tight_layout()
plt.show()

# 6. Average spending by category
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

average_spending = data[categories].mean().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
average_spending.plot(kind="bar", edgecolor="black")
plt.title("Average Monthly Spending by Category")
plt.xlabel("Expense Category")
plt.ylabel("Average Amount (RWF)")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()
