
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Locate the project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load training and testing datasets
train_file = project_folder / "data" / "regression_train.csv"
test_file = project_folder / "data" / "regression_test.csv"

train_data = pd.read_csv(train_file)
test_data = pd.read_csv(test_file)

# 3. Define input features
features = [
    "month_index",
    "income",
    "total_expenses",
    "loan_repayment",
    "savings"
]

target = "next_month_expenses"

# 4. Separate inputs and target
X_train = train_data[features]
y_train = train_data[target]

X_test = test_data[features]
y_test = test_data[target]

# 5. Create the machine-learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regression", LinearRegression())
])

# 6. Train the model
print("\nTraining Linear Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")

# 7. Make predictions
predictions = model.predict(X_test)

# 8. Evaluate model performance
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print("Mean Absolute Error (MAE):", round(mae, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R-squared (R2):", round(r2, 4))

# 9. Compare actual and predicted expenses
results = test_data[
    ["user_id", "month_index", target]
].copy()

results["predicted_expenses"] = predictions.round(2)

print("\n========== ACTUAL VS PREDICTED ==========")
print(results.head(10).to_string(index=False))

# 10. Save the trained model
model_file = project_folder / "ml" / "linear_regression_model.pkl"

joblib.dump(model, model_file)

print("\nTrained model saved successfully!")
print("Model location:", model_file)
