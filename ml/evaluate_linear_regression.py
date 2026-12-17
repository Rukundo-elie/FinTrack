
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load testing data
test_file = project_folder / "data" / "regression_test.csv"
test_data = pd.read_csv(test_file)

# 3. Load trained model
model_file = project_folder / "ml" / "linear_regression_model.pkl"
model = joblib.load(model_file)

# 4. Define input features
features = [
    "month_index",
    "income",
    "total_expenses",
    "loan_repayment",
    "savings"
]

target = "next_month_expenses"

# 5. Prepare testing inputs
X_test = test_data[features]
y_test = test_data[target]

# 6. Generate predictions
predictions = model.predict(X_test)

# 7. Calculate performance metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL EVALUATION ==========")
print("MAE:", round(mae, 2), "RWF")
print("RMSE:", round(rmse, 2), "RWF")
print("R2:", round(r2, 4))

# 8. Compare actual and predicted values
plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.5)

# Reference line for perfect predictions
minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted Expenses")
plt.xlabel("Actual Expenses (RWF)")
plt.ylabel("Predicted Expenses (RWF)")
plt.tight_layout()
plt.show()

# 9. Display prediction errors
errors = y_test - predictions

plt.figure(figsize=(8, 5))
plt.hist(errors, bins=25, edgecolor="black")
plt.title("Distribution of Prediction Errors")
plt.xlabel("Prediction Error (RWF)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()

print("\nEvaluation and visualization completed!")
