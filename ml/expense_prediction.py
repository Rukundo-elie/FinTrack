
# ==================================================
# FINTRACK - LINEAR REGRESSION EXPENSE PREDICTION
# Project: An Intelligent Financial Management
#          and Prediction System
# ==================================================

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ==================================================
# 2. Locate and load the financial dataset
# ==================================================

project_folder = Path(__file__).resolve().parent.parent

csv_file = project_folder / "data" / "financial_data.csv"

if not csv_file.exists():
    print("ERROR: financial_data.csv was not found.")

else:
    data = pd.read_csv(csv_file)

    print("\n========== FINTRACK FINANCIAL DATA ==========")
    print(data)

    # ==================================================
    # 3. Prepare input (X) and target (y)
    # ==================================================

    X = data[["month"]]
    y = data["total_expenses"]

    print("\nInput data (X):")
    print(X)

    print("\nTarget data (y):")
    print(y)

    # ==================================================
    # 4. Split data into training and testing sets
    # ==================================================

    # First 9 months: training data
    X_train = X.iloc[:9]
    y_train = y.iloc[:9]

    # Last 3 months: testing data
    X_test = X.iloc[9:]
    y_test = y.iloc[9:]

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # ==================================================
    # 5. Create and train the Linear Regression model
    # ==================================================

    model = LinearRegression()

    model.fit(X_train, y_train)

    print("\n========== MODEL TRAINED SUCCESSFULLY ==========")

    # Display what the model learned
    print("Slope (coefficient):", model.coef_[0])
    print("Intercept:", model.intercept_)

    # ==================================================
    # 6. Test the model using the last 3 months
    # ==================================================

    y_predicted = model.predict(X_test)

    print("\n========== ACTUAL VS PREDICTED EXPENSES ==========")

    results = pd.DataFrame({
        "Month": X_test["month"].values,
        "Actual Expenses": y_test.values,
        "Predicted Expenses": y_predicted.round(2)
    })

    print(results)

    # Calculate prediction error
    mae = mean_absolute_error(y_test, y_predicted)

    print("\nMean Absolute Error (MAE):", round(mae, 2), "RWF")

    # ==================================================
    # 7. Predict expenses for month 13
    # ==================================================

    next_month = pd.DataFrame({"month": [13]})

    predicted_expenses = model.predict(next_month)

    print("\n========== FINTRACK MONTH 13 PREDICTION ==========")

    print(
        "Estimated expenses for month 13:",
        round(predicted_expenses[0], 2),
        "RWF"
    )

    # ==================================================
    # 8. Visualize actual data and predictions
    # ==================================================

    plt.figure(figsize=(10, 6))

    # Show all actual financial records
    plt.scatter(
        X["month"],
        y,
        color="blue",
        label="Actual Expenses"
    )

    # Draw the learned regression line
    plt.plot(
        X["month"],
        model.predict(X),
        color="red",
        label="Regression Line"
    )

    # Highlight month 13 prediction
    plt.scatter(
        [13],
        predicted_expenses,
        color="green",
        marker="*",
        s=200,
        label="Month 13 Prediction"
    )

    plt.title("FinTrack - Monthly Expense Prediction")
    plt.xlabel("Month")
    plt.ylabel("Expenses (RWF)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
