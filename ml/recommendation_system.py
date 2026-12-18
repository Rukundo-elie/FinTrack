
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

data = pd.read_csv(
    project_folder / "data" / "engineered_financial_data.csv"
)

category_columns = [
    "food_ratio",
    "transport_ratio",
    "housing_ratio",
    "education_ratio",
    "healthcare_ratio",
    "entertainment_ratio",
    "utilities_ratio",
    "other_expenses_ratio"
]

# Select five users for testing
selected_users = ["U001", "U002", "U003", "U004", "U005"]

all_results = []

for user_id in selected_users:

    user_data = data[data["user_id"] == user_id].sort_values(
        "month_index"
    )

    if user_data.empty:
        continue

    latest = user_data.iloc[-1]
    recommendations = []

    expense_ratio = latest["expense_to_income_ratio"]
    savings_rate = latest["savings_rate"]
    loan_ratio = latest["loan_repayment_ratio"]

    if expense_ratio > 0.80:
        recommendations.append(
            "Review non-essential spending."
        )

    if savings_rate < 0.10:
        recommendations.append(
            "Consider increasing monthly savings."
        )

    if loan_ratio > 0.25:
        recommendations.append(
            "Review your loan repayment budget."
        )

    highest_category = latest[category_columns].idxmax()

    recommendations.append(
        f"Review your {highest_category.replace('_ratio', '')} spending."
    )

    for recommendation in recommendations:
        all_results.append({
            "user_id": user_id,
            "month": latest["month_index"],
            "recommendation": recommendation
        })

# Save recommendations
recommendation_data = pd.DataFrame(all_results)

recommendation_data.to_csv(
    project_folder / "data" / "user_recommendations.csv",
    index=False
)

print("========== MULTI-USER RECOMMENDATIONS ==========")
print(recommendation_data.to_string(index=False))

print("\nRecommendations saved successfully!")
