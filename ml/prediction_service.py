
import pandas as pd
import joblib
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent.parent

# Load trained models
regression_model = joblib.load(
    PROJECT_FOLDER / "ml" / "linear_regression_model.pkl"
)

clustering_model = joblib.load(
    PROJECT_FOLDER / "ml" / "kmeans_model.pkl"
)

# Load the clustering scaler
clustering_scaler = joblib.load(
    PROJECT_FOLDER / "ml" / "clustering_scaler.pkl"
)


def predict_next_month_expenses(
    month_index,
    income,
    total_expenses,
    loan_repayment,
    savings
):
    """Predict the user's next-month expenses."""

    input_data = pd.DataFrame([{
        "month_index": month_index,
        "income": income,
        "total_expenses": total_expenses,
        "loan_repayment": loan_repayment,
        "savings": savings
    }])

    prediction = regression_model.predict(input_data)

    return round(float(prediction[0]), 2)


def identify_financial_cluster(financial_data):
    """Identify the user's financial behaviour cluster."""

    input_data = pd.DataFrame([financial_data])

    # Ensure the same feature order as model training
    input_data = input_data[clustering_scaler.feature_names_in_]

    # Apply the saved scaler
    scaled_data = clustering_scaler.transform(input_data)

# Preserve feature names
    scaled_df = pd.DataFrame(
    scaled_data,
    columns=input_data.columns
)

# Predict cluster
    cluster = clustering_model.predict(scaled_df)

    return int(cluster[0])


if __name__ == "__main__":

    # Example financial information
    prediction = predict_next_month_expenses(
        month_index=24,
        income=300000,
        total_expenses=200000,
        loan_repayment=20000,
        savings=80000
    )

    print("Predicted next-month expenses:", prediction)

    example_features = {
        "expense_to_income_ratio": 0.67,
        "savings_rate": 0.27,
        "loan_repayment_ratio": 0.07,
        "food_ratio": 0.20,
        "transport_ratio": 0.10,
        "housing_ratio": 0.25,
        "education_ratio": 0.10,
        "healthcare_ratio": 0.05,
        "entertainment_ratio": 0.10,
        "utilities_ratio": 0.10,
        "other_expenses_ratio": 0.10
    }

    cluster = identify_financial_cluster(example_features)

    print("Assigned financial cluster:", cluster)
