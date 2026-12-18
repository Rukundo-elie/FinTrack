
import pandas as pd
from pathlib import Path

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load the selected regression dataset
csv_file = project_folder / "data" / "regression_dataset.csv"
data = pd.read_csv(csv_file)

# 3. Define the input features
features = [
    "month_index",
    "income",
    "total_expenses",
    "loan_repayment",
    "savings"
]

# 4. Define the prediction target
target = "next_month_expenses"

# 5. Divide records chronologically
training_data = data[data["month_index"] <= 18].copy()
testing_data = data[data["month_index"] > 18].copy()

# 6. Separate input features (X) and target (y)
X_train = training_data[features]
y_train = training_data[target]

X_test = testing_data[features]
y_test = testing_data[target]

# 7. Display dataset information
print("\n========== TRAINING DATA ==========")
print("Training records:", len(X_train))
print("Training features:", len(features))

print("\n========== TESTING DATA ==========")
print("Testing records:", len(X_test))
print("Testing features:", len(features))

print("\n========== FEATURE NAMES ==========")
print(features)

# 8. Save training and testing datasets
train_file = project_folder / "data" / "regression_train.csv"
test_file = project_folder / "data" / "regression_test.csv"

training_data.to_csv(train_file, index=False)
testing_data.to_csv(test_file, index=False)

print("\nTraining and testing datasets saved successfully!")
print("Training file:", train_file)
print("Testing file:", test_file)
