from collections import defaultdict
from datetime import date
from decimal import Decimal
from typing import Any

from ml.prediction_service import (
    identify_financial_cluster,
    predict_next_month_expenses,
)
from .models import (
    EXPENSE_CATEGORY_KEYS,
    Loan,
    LoanRepayment,
    SavingsContribution,
    SavingsGoal,
    Transaction,
    UserProfile,
)

CLUSTER_PROFILES = {
    0: {
        'id': 0,
        'name': 'High-Expenditure / Housing-Focused',
        'badge_color': 'amber',
        'description': (
            'Characterized by high expense-to-income ratios (~74%) and larger housing '
            'allocation, leaving a smaller monthly savings margin.'
        ),
        'benchmark_records': 889,
        'benchmark_income': 417463.23,
        'benchmark_expenses': 310918.34,
        'benchmark_savings': 49689.97,
    },
    1: {
        'id': 1,
        'name': 'Moderate-High Expenditure / Education & Diverse',
        'badge_color': 'blue',
        'description': (
            'Moderate-to-high spending relative to income (~71%) with elevated shares '
            'in education and miscellaneous expenses.'
        ),
        'benchmark_records': 640,
        'benchmark_income': 356948.13,
        'benchmark_expenses': 252776.81,
        'benchmark_savings': 51579.21,
    },
    2: {
        'id': 2,
        'name': 'Balanced Saver / Low-Expense',
        'badge_color': 'teal',
        'description': (
            'Disciplined spending relative to income (~53%) paired with the highest '
            'average monthly savings rate across all observed profiles.'
        ),
        'benchmark_records': 871,
        'benchmark_income': 423015.24,
        'benchmark_expenses': 225253.58,
        'benchmark_savings': 116680.32,
    },
}

CATEGORY_LABELS = dict(Transaction.EXPENSE_CATEGORY_CHOICES)


def _to_float(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, Decimal):
        return float(val)
    return float(val)


def get_or_create_profile(user) -> UserProfile:
    profile, _ = UserProfile.objects.get_or_create(user=user)
    return profile


def compute_financial_ratios(
    income: float,
    total_expenses: float,
    loan_repayment: float,
    savings: float,
    category_amounts: dict[str, float],
) -> dict[str, float]:
    """Compute the 11 normalized ratios expected by the K-Means clustering scaler."""
    safe_income = income if income > 0 else 0.0
    safe_expenses = total_expenses if total_expenses > 0 else 0.0

    ratios = {
        'expense_to_income_ratio': round(total_expenses / safe_income, 6) if safe_income > 0 else 0.0,
        'savings_rate': round(savings / safe_income, 6) if safe_income > 0 else 0.0,
        'loan_repayment_ratio': round(loan_repayment / safe_income, 6) if safe_income > 0 else 0.0,
    }
    for key in EXPENSE_CATEGORY_KEYS:
        amt = float(category_amounts.get(key, 0.0))
        ratios[f'{key}_ratio'] = round(amt / safe_expenses, 6) if safe_expenses > 0 else 0.0
    return ratios


def generate_budget_recommendations(
    profile: UserProfile,
    income: float,
    total_expenses: float,
    loan_repayment: float,
    savings: float,
    category_amounts: dict[str, float],
) -> list[dict[str, str]]:
    """Generate rule-based budgeting suggestions using user-defined thresholds."""
    if income <= 0 and total_expenses <= 0:
        return [
            {
                'severity': 'info',
                'title': 'Add monthly records',
                'message': 'Record your income and expenses for the month to unlock personalized budgeting suggestions.',
            }
        ]

    ratios = compute_financial_ratios(
        income=income,
        total_expenses=total_expenses,
        loan_repayment=loan_repayment,
        savings=savings,
        category_amounts=category_amounts,
    )

    max_exp = float(profile.max_expense_ratio) / 100.0
    min_sav = float(profile.min_savings_rate) / 100.0
    max_loan = float(profile.max_loan_ratio) / 100.0

    recommendations: list[dict[str, str]] = []

    if income > 0 and ratios['expense_to_income_ratio'] > max_exp:
        pct = ratios['expense_to_income_ratio'] * 100.0
        recommendations.append({
            'severity': 'warning',
            'title': 'High expense-to-income ratio',
            'message': (
                f"Expenses are {pct:.1f}% of income, above your {float(profile.max_expense_ratio):.0f}% "
                f"rule threshold. Review non-essential spending."
            ),
        })

    if income > 0 and ratios['savings_rate'] < min_sav:
        pct = ratios['savings_rate'] * 100.0
        recommendations.append({
            'severity': 'warning',
            'title': 'Savings below target',
            'message': (
                f"Savings rate is {pct:.1f}% of income, below your {float(profile.min_savings_rate):.0f}% "
                f"target. Consider increasing monthly savings."
            ),
        })

    if income > 0 and ratios['loan_repayment_ratio'] > max_loan:
        pct = ratios['loan_repayment_ratio'] * 100.0
        recommendations.append({
            'severity': 'danger',
            'title': 'Elevated loan burden',
            'message': (
                f"Loan repayments account for {pct:.1f}% of income, exceeding your "
                f"{float(profile.max_loan_ratio):.0f}% threshold. Review your loan repayment budget."
            ),
        })

    if total_expenses > 0:
        non_zero_cats = {k: float(category_amounts.get(k, 0.0)) for k in EXPENSE_CATEGORY_KEYS}
        top_cat = max(non_zero_cats, key=non_zero_cats.get)
        top_amt = non_zero_cats[top_cat]
        if top_amt > 0:
            share_pct = (top_amt / total_expenses) * 100.0
            label = CATEGORY_LABELS.get(top_cat, top_cat.replace('_', ' ').title())
            recommendations.append({
                'severity': 'info',
                'title': f'Top spending category: {label}',
                'message': (
                    f"{label} makes up {share_pct:.1f}% ({top_amt:,.0f} {profile.currency}) "
                    f"of your monthly expenses. Review your {top_cat.replace('_', ' ')} spending."
                ),
            })

    if not any(r['severity'] in ('warning', 'danger') for r in recommendations):
        recommendations.insert(0, {
            'severity': 'success',
            'title': 'Budget rules on track',
            'message': (
                'Your spending, savings, and loan repayment ratios are all within your '
                'defined thresholds.'
            ),
        })

    return recommendations


def get_monthly_summaries(user) -> list[dict[str, Any]]:
    """Aggregate user transactions, savings deposits, and loan repayments by YYYY-MM."""
    buckets: dict[str, dict[str, Any]] = defaultdict(lambda: {
        'income': 0.0,
        'total_expenses': 0.0,
        'recorded_savings': 0.0,
        'loan_repayment': 0.0,
        'categories': {k: 0.0 for k in EXPENSE_CATEGORY_KEYS},
        'transaction_count': 0,
    })

    for tx in Transaction.objects.filter(user=user):
        ym = tx.date.strftime('%Y-%m')
        amt = _to_float(tx.amount)
        buckets[ym]['transaction_count'] += 1
        if tx.transaction_type == Transaction.INCOME:
            buckets[ym]['income'] += amt
        else:
            buckets[ym]['total_expenses'] += amt
            if tx.category in buckets[ym]['categories']:
                buckets[ym]['categories'][tx.category] += amt
            else:
                buckets[ym]['categories']['other_expenses'] += amt

    for contrib in SavingsContribution.objects.filter(goal__user=user):
        ym = contrib.date.strftime('%Y-%m')
        buckets[ym]['recorded_savings'] += _to_float(contrib.amount)

    for rep in LoanRepayment.objects.filter(loan__user=user):
        ym = rep.date.strftime('%Y-%m')
        buckets[ym]['loan_repayment'] += _to_float(rep.amount)

    sorted_months = sorted(buckets.keys())
    summaries = []
    for idx, ym in enumerate(sorted_months, start=1):
        row = buckets[ym]
        income = round(row['income'], 2)
        expenses = round(row['total_expenses'], 2)
        loan_rep = round(row['loan_repayment'], 2)
        recorded_sav = round(row['recorded_savings'], 2)
        # Use explicit savings deposits when logged; otherwise derive non-negative residual cashflow
        savings = recorded_sav if recorded_sav > 0 else round(max(0.0, income - expenses - loan_rep), 2)

        year_str, mon_str = ym.split('-')
        label = date(int(year_str), int(mon_str), 1).strftime('%b %Y')

        summaries.append({
            'ym': ym,
            'label': label,
            'month_index': idx,
            'income': income,
            'total_expenses': expenses,
            'loan_repayment': loan_rep,
            'savings': savings,
            'recorded_savings': recorded_sav,
            'net_balance': round(income - expenses - loan_rep, 2),
            'categories': {k: round(v, 2) for k, v in row['categories'].items()},
            'transaction_count': row['transaction_count'],
        })

    return summaries


def run_ml_analysis(
    profile: UserProfile,
    month_index: int,
    income: float,
    total_expenses: float,
    loan_repayment: float,
    savings: float,
    category_amounts: dict[str, float],
) -> dict[str, Any]:
    """Run Linear Regression forecast, K-Means clustering, and rule-based suggestions."""
    has_activity = (income > 0 or total_expenses > 0)

    if has_activity:
        predicted_expenses = max(
            0.0,
            predict_next_month_expenses(
                month_index=month_index,
                income=income,
                total_expenses=total_expenses,
                loan_repayment=loan_repayment,
                savings=savings,
            ),
        )
        ratios = compute_financial_ratios(
            income=income,
            total_expenses=total_expenses,
            loan_repayment=loan_repayment,
            savings=savings,
            category_amounts=category_amounts,
        )
        cluster_id = identify_financial_cluster(ratios)
        cluster_info = CLUSTER_PROFILES.get(cluster_id, CLUSTER_PROFILES[0])
    else:
        predicted_expenses = 0.0
        ratios = compute_financial_ratios(0.0, 0.0, 0.0, 0.0, {})
        cluster_id = None
        cluster_info = None

    delta = round(predicted_expenses - total_expenses, 2)
    delta_pct = round((delta / total_expenses) * 100.0, 1) if total_expenses > 0 else 0.0

    recommendations = generate_budget_recommendations(
        profile=profile,
        income=income,
        total_expenses=total_expenses,
        loan_repayment=loan_repayment,
        savings=savings,
        category_amounts=category_amounts,
    )

    return {
        'has_activity': has_activity,
        'predicted_expenses': round(predicted_expenses, 2),
        'baseline_expenses': round(total_expenses, 2),
        'delta': delta,
        'delta_pct': delta_pct,
        'ratios': ratios,
        'cluster_id': cluster_id,
        'cluster': cluster_info,
        'recommendations': recommendations,
    }


def get_user_dashboard_context(user, selected_ym: str | None = None) -> dict[str, Any]:
    """Build complete financial summary, ML prediction, cluster, and chart payloads."""
    profile = get_or_create_profile(user)
    summaries = get_monthly_summaries(user)

    if summaries:
        if selected_ym:
            active = next((m for m in summaries if m['ym'] == selected_ym), summaries[-1])
        else:
            active = summaries[-1]
    else:
        today = date.today()
        active = {
            'ym': today.strftime('%Y-%m'),
            'label': today.strftime('%b %Y'),
            'month_index': 1,
            'income': 0.0,
            'total_expenses': 0.0,
            'loan_repayment': 0.0,
            'savings': 0.0,
            'recorded_savings': 0.0,
            'net_balance': 0.0,
            'categories': {k: 0.0 for k in EXPENSE_CATEGORY_KEYS},
            'transaction_count': 0,
        }

    ml_result = run_ml_analysis(
        profile=profile,
        month_index=active['month_index'],
        income=active['income'],
        total_expenses=active['total_expenses'],
        loan_repayment=active['loan_repayment'],
        savings=active['savings'],
        category_amounts=active['categories'],
    )

    goals = SavingsGoal.objects.filter(user=user)
    loans = Loan.objects.filter(user=user)
    total_saved = sum(_to_float(g.current_amount) for g in goals)
    total_goal_target = sum(_to_float(g.target_amount) for g in goals)
    total_loan_remaining = sum(_to_float(l.remaining_balance) for l in loans if l.status == Loan.ACTIVE)

    category_breakdown = [
        {
            'key': k,
            'label': CATEGORY_LABELS[k],
            'amount': active['categories'].get(k, 0.0),
            'share_pct': round(
                (active['categories'].get(k, 0.0) / active['total_expenses']) * 100.0, 1
            ) if active['total_expenses'] > 0 else 0.0,
        }
        for k in EXPENSE_CATEGORY_KEYS
    ]
    category_breakdown.sort(key=lambda item: item['amount'], reverse=True)

    return {
        'profile': profile,
        'summaries': summaries,
        'active_month': active,
        'ml': ml_result,
        'category_breakdown': category_breakdown,
        'total_saved': round(total_saved, 2),
        'total_goal_target': round(total_goal_target, 2),
        'total_loan_remaining': round(total_loan_remaining, 2),
        'cluster_profiles': list(CLUSTER_PROFILES.values()),
    }
