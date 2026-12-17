
import pandas as pd
import joblib

from pathlib import Path

# 1. Locate project folder
project_folder = Path(__file__).resolve().parent.parent

# 2. Load testing dataset
test_file = project_folder / "data" / "regression_test.csv"
data = pd.read_csv(test_file)

# 3. Load trained model
model_file = project_folder / "ml" / "linear_regression_model.pkl"
model = joblib.load(model_file)

# 4. Select a user
user_id = "U001"

user_data = data[data["user_id"] == user_id]

if user_data.empty:
    print("User not found in testing dataset.")

else:
    # 5. Select the user's latest available testing record
    latest_record = user_data.sort_values(
        "month_index"
    ).iloc[[-1]]

    # 6. Select model input features
    features = [
        "month_index",
        "income",
        "total_expenses",
        "loan_repayment",
        "savings"
    ]

    X_user = latest_record[features]

    # 7. Predict next month's expenses
    prediction = model.predict(X_user)[0]

    # 8. Display prediction
    print("\n========== FINTRACK USER PREDICTION ==========")
    print("User ID:", user_id)
    print("Current month:", latest_record["month_index"].iloc[0])
    print("Current income:", latest_record["income"].iloc[0], "RWF")
    print("Current expenses:", latest_record["total_expenses"].iloc[0], "RWF")

    print(
        "Predicted next-month expenses:",
        round(prediction, 2),
        "RWF"
    )

    # 9. Compare with known target for this historical test record
    actual = latest_record["next_month_expenses"].iloc[0]

    print("Actual next-month expenses:", actual, "RWF")
    print("Prediction error:", round(abs(actual - prediction), 2), "RWF")
