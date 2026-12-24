import csv
import json
from decimal import Decimal

from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib.auth.views import LoginView
from django.db import transaction as db_transaction
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from .forms import (
    LoanForm,
    LoanRepaymentForm,
    RegisterForm,
    SavingsContributionForm,
    SavingsGoalForm,
    TransactionForm,
    UserAccountForm,
    UserProfileForm,
)
from .management.commands.seed_demo import seed_user_demo_data
from .models import (
    EXPENSE_CATEGORY_KEYS,
    Loan,
    SavingsGoal,
    Transaction,
)
from .services import (
    CLUSTER_PROFILES,
    get_monthly_summaries,
    get_or_create_profile,
    get_user_dashboard_context,
    run_ml_analysis,
)


def home_view(request):
    if request.user.is_authenticated:
        return redirect('finance:dashboard')
    return render(request, 'finance/home.html')


class FinTrackLoginView(LoginView):
    template_name = 'finance/login.html'
    redirect_authenticated_user = True


def register_view(request):
    if request.user.is_authenticated:
        return redirect('finance:dashboard')

    if request.method == 'POST':
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, 'Welcome to FinTrack! Your account is ready.')
            return redirect('finance:dashboard')
    else:
        form = RegisterForm()

    return render(request, 'finance/register.html', {'form': form})


@require_POST
def demo_login_view(request):
    user, created = User.objects.get_or_create(
        username='demo',
        defaults={'email': 'demo@fintrack.local', 'first_name': 'Alex', 'last_name': 'Mugisha'},
    )
    if created:
        user.set_password('FinTrack2026!')
        user.save()
    seed_user_demo_data(user, reset=False)
    login(request, user)
    messages.info(request, 'Signed in with the FinTrack demo account (6 months of sample data loaded).')
    return redirect('finance:dashboard')


@login_required
def dashboard_view(request):
    selected_ym = request.GET.get('month')
    ctx = get_user_dashboard_context(request.user, selected_ym=selected_ym)
    ctx['recent_transactions'] = Transaction.objects.filter(user=request.user)[:6]
    ctx['savings_goals'] = SavingsGoal.objects.filter(user=request.user)[:3]
    ctx['active_loans'] = Loan.objects.filter(user=request.user, status=Loan.ACTIVE)[:3]
    ctx['chart_months_json'] = json.dumps([
        {
            'label': m['label'],
            'income': m['income'],
            'expenses': m['total_expenses'],
            'savings': m['savings'],
            'loan': m['loan_repayment'],
        }
        for m in ctx['summaries']
    ])
    ctx['chart_categories_json'] = json.dumps([
        {'label': c['label'], 'amount': c['amount'], 'share_pct': c['share_pct']}
        for c in ctx['category_breakdown']
        if c['amount'] > 0
    ])
    return render(request, 'finance/dashboard.html', ctx)


@login_required
def transactions_view(request):
    if request.method == 'POST':
        form = TransactionForm(request.POST)
        if form.is_valid():
            tx = form.save(commit=False)
            tx.user = request.user
            tx.save()
            messages.success(request, 'Transaction recorded successfully.')
            return redirect('finance:transactions')
    else:
        form = TransactionForm()

    qs = Transaction.objects.filter(user=request.user)
    tx_type = request.GET.get('type', '').strip()
    category = request.GET.get('category', '').strip()
    month = request.GET.get('month', '').strip()
    search = request.GET.get('q', '').strip()

    if tx_type in (Transaction.INCOME, Transaction.EXPENSE):
        qs = qs.filter(transaction_type=tx_type)
    if category:
        qs = qs.filter(category=category)
    if month and len(month) == 7 and '-' in month:
        year_s, mon_s = month.split('-', 1)
        if year_s.isdigit() and mon_s.isdigit():
            qs = qs.filter(date__year=int(year_s), date__month=int(mon_s))
    if search:
        qs = qs.filter(description__icontains=search)

    profile = get_or_create_profile(request.user)
    total_income = sum(float(t.amount) for t in qs if t.transaction_type == Transaction.INCOME)
    total_expense = sum(float(t.amount) for t in qs if t.transaction_type == Transaction.EXPENSE)

    return render(request, 'finance/transactions.html', {
        'form': form,
        'transactions': qs,
        'profile': profile,
        'total_income': total_income,
        'total_expense': total_expense,
        'filter_type': tx_type,
        'filter_category': category,
        'filter_month': month,
        'filter_q': search,
        'income_categories': Transaction.INCOME_CATEGORY_CHOICES,
        'expense_categories': Transaction.EXPENSE_CATEGORY_CHOICES,
        'all_categories': Transaction.CATEGORY_CHOICES,
    })


@login_required
def transaction_edit_view(request, pk):
    tx = get_object_or_404(Transaction, pk=pk, user=request.user)
    if request.method == 'POST':
        form = TransactionForm(request.POST, instance=tx)
        if form.is_valid():
            form.save()
            messages.success(request, 'Transaction updated.')
            return redirect('finance:transactions')
    else:
        form = TransactionForm(instance=tx)

    return render(request, 'finance/transaction_edit.html', {
        'form': form,
        'tx': tx,
        'income_categories': Transaction.INCOME_CATEGORY_CHOICES,
        'expense_categories': Transaction.EXPENSE_CATEGORY_CHOICES,
    })


@login_required
@require_POST
def transaction_delete_view(request, pk):
    tx = get_object_or_404(Transaction, pk=pk, user=request.user)
    tx.delete()
    messages.success(request, 'Transaction deleted.')
    return redirect('finance:transactions')


@login_required
def savings_loans_view(request):
    goal_form = SavingsGoalForm(prefix='goal')
    loan_form = LoanForm(prefix='loan')

    if request.method == 'POST':
        action = request.POST.get('action')
        if action == 'create_goal':
            goal_form = SavingsGoalForm(request.POST, prefix='goal')
            if goal_form.is_valid():
                goal = goal_form.save(commit=False)
                goal.user = request.user
                goal.save()
                messages.success(request, f'Savings goal "{goal.title}" added.')
                return redirect('finance:savings_loans')
        elif action == 'create_loan':
            loan_form = LoanForm(request.POST, prefix='loan')
            if loan_form.is_valid():
                loan = loan_form.save(commit=False)
                loan.user = request.user
                if loan.remaining_balance == Decimal('0.00'):
                    loan.status = Loan.PAID_OFF
                loan.save()
                messages.success(request, f'Loan "{loan.title}" added.')
                return redirect('finance:savings_loans')

    profile = get_or_create_profile(request.user)
    goals = SavingsGoal.objects.filter(user=request.user).prefetch_related('contributions')
    loans = Loan.objects.filter(user=request.user).prefetch_related('repayments')

    return render(request, 'finance/savings_loans.html', {
        'profile': profile,
        'goals': goals,
        'loans': loans,
        'goal_form': goal_form,
        'loan_form': loan_form,
        'contribution_form': SavingsContributionForm(),
        'repayment_form': LoanRepaymentForm(),
    })


@login_required
@require_POST
def add_savings_contribution_view(request, pk):
    goal = get_object_or_404(SavingsGoal, pk=pk, user=request.user)
    form = SavingsContributionForm(request.POST)
    if form.is_valid():
        with db_transaction.atomic():
            contrib = form.save(commit=False)
            contrib.goal = goal
            contrib.save()
            goal.current_amount += contrib.amount
            goal.save()
        messages.success(request, f'Added {contrib.amount:,.0f} to "{goal.title}".')
    else:
        messages.error(request, 'Please provide a valid positive contribution amount.')
    return redirect('finance:savings_loans')


@login_required
@require_POST
def delete_savings_goal_view(request, pk):
    goal = get_object_or_404(SavingsGoal, pk=pk, user=request.user)
    goal.delete()
    messages.success(request, 'Savings goal removed.')
    return redirect('finance:savings_loans')


@login_required
@require_POST
def add_loan_repayment_view(request, pk):
    loan = get_object_or_404(Loan, pk=pk, user=request.user)
    form = LoanRepaymentForm(request.POST)
    if form.is_valid():
        with db_transaction.atomic():
            rep = form.save(commit=False)
            rep.loan = loan
            rep.save()
            loan.remaining_balance = max(Decimal('0.00'), loan.remaining_balance - rep.amount)
            if loan.remaining_balance == Decimal('0.00'):
                loan.status = Loan.PAID_OFF
            loan.save()
        messages.success(request, f'Recorded repayment of {rep.amount:,.0f} for "{loan.title}".')
    else:
        messages.error(request, 'Please provide a valid positive repayment amount.')
    return redirect('finance:savings_loans')


@login_required
@require_POST
def delete_loan_view(request, pk):
    loan = get_object_or_404(Loan, pk=pk, user=request.user)
    loan.delete()
    messages.success(request, 'Loan record removed.')
    return redirect('finance:savings_loans')


@login_required
def predictions_view(request):
    selected_ym = request.GET.get('month')
    ctx = get_user_dashboard_context(request.user, selected_ym=selected_ym)
    ctx['cluster_profiles_json'] = json.dumps(list(CLUSTER_PROFILES.values()))
    return render(request, 'finance/predictions.html', ctx)


@login_required
def reports_view(request):
    profile = get_or_create_profile(request.user)
    summaries = get_monthly_summaries(request.user)
    totals = {
        'income': round(sum(m['income'] for m in summaries), 2),
        'expenses': round(sum(m['total_expenses'] for m in summaries), 2),
        'savings': round(sum(m['savings'] for m in summaries), 2),
        'loans': round(sum(m['loan_repayment'] for m in summaries), 2),
    }
    return render(request, 'finance/reports.html', {
        'profile': profile,
        'summaries': summaries,
        'totals': totals,
    })


@login_required
def export_report_csv(request):
    summaries = get_monthly_summaries(request.user)
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="fintrack_monthly_report.csv"'

    writer = csv.writer(response)
    writer.writerow([
        'Month',
        'Income',
        'Total Expenses',
        'Savings',
        'Loan Repayment',
        'Net Balance',
        *EXPENSE_CATEGORY_KEYS,
    ])
    for m in summaries:
        writer.writerow([
            m['ym'],
            m['income'],
            m['total_expenses'],
            m['savings'],
            m['loan_repayment'],
            m['net_balance'],
            *[m['categories'].get(k, 0.0) for k in EXPENSE_CATEGORY_KEYS],
        ])
    return response


@login_required
def profile_view(request):
    profile = get_or_create_profile(request.user)
    if request.method == 'POST':
        account_form = UserAccountForm(request.POST, instance=request.user)
        profile_form = UserProfileForm(request.POST, instance=profile)
        if account_form.is_valid() and profile_form.is_valid():
            account_form.save()
            profile_form.save()
            messages.success(request, 'Profile and budgeting rules updated.')
            return redirect('finance:profile')
    else:
        account_form = UserAccountForm(instance=request.user)
        profile_form = UserProfileForm(instance=profile)

    return render(request, 'finance/profile.html', {
        'account_form': account_form,
        'profile_form': profile_form,
        'profile': profile,
    })


# -------------------- JSON API Endpoints --------------------


def _parse_non_negative_float(payload: dict, key: str, default: float = 0.0) -> tuple[float | None, str | None]:
    raw = payload.get(key, default)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"'{key}' must be a valid number."
    if val < 0:
        return None, f"'{key}' cannot be negative."
    return val, None


@require_GET
def api_summary(request):
    if not request.user.is_authenticated:
        return JsonResponse({'error': 'Authentication required.'}, status=401)
    selected_ym = request.GET.get('month')
    ctx = get_user_dashboard_context(request.user, selected_ym=selected_ym)
    return JsonResponse({
        'currency': ctx['profile'].currency,
        'active_month': ctx['active_month'],
        'ml': ctx['ml'],
        'category_breakdown': ctx['category_breakdown'],
        'summaries': ctx['summaries'],
    })


@require_POST
def api_predict(request):
    if not request.user.is_authenticated:
        return JsonResponse({'error': 'Authentication required.'}, status=401)

    try:
        payload = json.loads(request.body.decode('utf-8') or '{}')
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    errors = {}
    parsed = {}
    for field, default in (
        ('month_index', 1),
        ('income', 0.0),
        ('total_expenses', 0.0),
        ('loan_repayment', 0.0),
        ('savings', 0.0),
    ):
        val, err = _parse_non_negative_float(payload, field, default)
        if err:
            errors[field] = err
        else:
            parsed[field] = val

    if parsed.get('month_index', 1) < 1:
        errors['month_index'] = "'month_index' must be at least 1."

    if errors:
        return JsonResponse({'error': 'Validation failed.', 'details': errors}, status=400)

    profile = get_or_create_profile(request.user)
    categories_raw = payload.get('categories') or {}
    category_amounts = {}
    for key in EXPENSE_CATEGORY_KEYS:
        val, err = _parse_non_negative_float(categories_raw, key, 0.0)
        if err:
            return JsonResponse({'error': 'Validation failed.', 'details': {key: err}}, status=400)
        category_amounts[key] = val

    # If caller omitted detailed categories, spread total_expenses proportionally for ratios
    if sum(category_amounts.values()) == 0 and parsed['total_expenses'] > 0:
        category_amounts['other_expenses'] = parsed['total_expenses']

    result = run_ml_analysis(
        profile=profile,
        month_index=int(parsed['month_index']),
        income=parsed['income'],
        total_expenses=parsed['total_expenses'],
        loan_repayment=parsed['loan_repayment'],
        savings=parsed['savings'],
        category_amounts=category_amounts,
    )
    return JsonResponse(result)


@require_POST
def api_cluster(request):
    if not request.user.is_authenticated:
        return JsonResponse({'error': 'Authentication required.'}, status=401)

    try:
        payload = json.loads(request.body.decode('utf-8') or '{}')
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON payload.'}, status=400)

    income, err_inc = _parse_non_negative_float(payload, 'income', 0.0)
    total_expenses, err_exp = _parse_non_negative_float(payload, 'total_expenses', 0.0)
    loan_repayment, err_loan = _parse_non_negative_float(payload, 'loan_repayment', 0.0)
    savings, err_sav = _parse_non_negative_float(payload, 'savings', 0.0)

    errors = {}
    if err_inc:
        errors['income'] = err_inc
    if err_exp:
        errors['total_expenses'] = err_exp
    if err_loan:
        errors['loan_repayment'] = err_loan
    if err_sav:
        errors['savings'] = err_sav
    if not errors and income <= 0:
        errors['income'] = "'income' must be greater than 0 to compute financial ratios."

    categories_raw = payload.get('categories') or {}
    category_amounts = {}
    for key in EXPENSE_CATEGORY_KEYS:
        val, err = _parse_non_negative_float(categories_raw, key, 0.0)
        if err:
            errors[key] = err
        else:
            category_amounts[key] = val

    if errors:
        return JsonResponse({'error': 'Validation failed.', 'details': errors}, status=400)

    if sum(category_amounts.values()) == 0 and total_expenses > 0:
        category_amounts['other_expenses'] = total_expenses

    profile = get_or_create_profile(request.user)
    result = run_ml_analysis(
        profile=profile,
        month_index=int(payload.get('month_index', 1)),
        income=income,
        total_expenses=total_expenses,
        loan_repayment=loan_repayment,
        savings=savings,
        category_amounts=category_amounts,
    )
    return JsonResponse({
        'cluster_id': result['cluster_id'],
        'cluster': result['cluster'],
        'ratios': result['ratios'],
        'recommendations': result['recommendations'],
    })
