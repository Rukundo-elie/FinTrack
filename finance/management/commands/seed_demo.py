from datetime import date
from decimal import Decimal
from django.contrib.auth.models import User
from django.core.management.base import BaseCommand

from finance.models import (
    Loan,
    LoanRepayment,
    SavingsContribution,
    SavingsGoal,
    Transaction,
    UserProfile,
)


def seed_user_demo_data(user: User, reset: bool = False) -> dict[str, int]:
    """Populate 6 months of realistic personal finance data for a user."""
    if reset:
        Transaction.objects.filter(user=user).delete()
        SavingsGoal.objects.filter(user=user).delete()
        Loan.objects.filter(user=user).delete()

    UserProfile.objects.get_or_create(
        user=user,
        defaults={
            'currency': 'RWF',
            'monthly_income_target': Decimal('450000.00'),
            'max_expense_ratio': Decimal('80.00'),
            'min_savings_rate': Decimal('10.00'),
            'max_loan_ratio': Decimal('25.00'),
        },
    )

    if Transaction.objects.filter(user=user).exists():
        return {'transactions': 0, 'goals': 0, 'loans': 0}

    # 6 monthly snapshots (Jul 2026 - Dec 2026) consistent with FinTrack dataset scales (RWF)
    monthly_plan = [
        (date(2026, 7, 5), 420000, {'housing': 85000, 'food': 68000, 'transport': 32000, 'utilities': 24000, 'education': 28000, 'healthcare': 14000, 'entertainment': 19000, 'other_expenses': 16000}, 75000, 35000),
        (date(2026, 8, 5), 425000, {'housing': 85000, 'food': 71000, 'transport': 34000, 'utilities': 23000, 'education': 26000, 'healthcare': 12000, 'entertainment': 22000, 'other_expenses': 18000}, 80000, 35000),
        (date(2026, 9, 5), 435000, {'housing': 85000, 'food': 66000, 'transport': 30000, 'utilities': 25000, 'education': 42000, 'healthcare': 15000, 'entertainment': 17000, 'other_expenses': 15000}, 78000, 35000),
        (date(2026, 10, 5), 440000, {'housing': 85000, 'food': 69000, 'transport': 31000, 'utilities': 24000, 'education': 27000, 'healthcare': 18000, 'entertainment': 20000, 'other_expenses': 14000}, 85000, 35000),
        (date(2026, 11, 5), 450000, {'housing': 85000, 'food': 64000, 'transport': 29000, 'utilities': 22000, 'education': 25000, 'healthcare': 11000, 'entertainment': 18000, 'other_expenses': 13000}, 95000, 35000),
        (date(2026, 12, 5), 460000, {'housing': 85000, 'food': 72000, 'transport': 33000, 'utilities': 24500, 'education': 26000, 'healthcare': 13500, 'entertainment': 23000, 'other_expenses': 16000}, 92000, 35000),
    ]

    emergency_goal = SavingsGoal.objects.create(
        user=user,
        title='Emergency Reserve Fund',
        target_amount=Decimal('1000000.00'),
        current_amount=Decimal('0.00'),
        target_date=date(2027, 6, 30),
        notes='6-month household emergency buffer',
    )
    laptop_goal = SavingsGoal.objects.create(
        user=user,
        title='Workstation Upgrade',
        target_amount=Decimal('650000.00'),
        current_amount=Decimal('180000.00'),
        target_date=date(2027, 3, 15),
        notes='Development hardware savings',
    )

    education_loan = Loan.objects.create(
        user=user,
        title='Tuition & Training Loan',
        lender='Umurenge SACCO',
        total_amount=Decimal('840000.00'),
        remaining_balance=Decimal('840000.00'),
        monthly_payment=Decimal('35000.00'),
        due_date=date(2027, 12, 31),
    )

    tx_count = 0
    for base_dt, income, expenses, sav_amt, loan_amt in monthly_plan:
        Transaction.objects.create(
            user=user,
            transaction_type=Transaction.INCOME,
            category='salary',
            amount=Decimal(str(income)),
            date=base_dt,
            description=f'Monthly salary ({base_dt.strftime("%b %Y")})',
        )
        tx_count += 1

        for idx, (cat, amt) in enumerate(expenses.items(), start=1):
            tx_date = base_dt.replace(day=min(28, 6 + idx * 2))
            Transaction.objects.create(
                user=user,
                transaction_type=Transaction.EXPENSE,
                category=cat,
                amount=Decimal(str(amt)),
                date=tx_date,
                description=f'{cat.replace("_", " ").title()} expense',
            )
            tx_count += 1

        SavingsContribution.objects.create(
            goal=emergency_goal,
            amount=Decimal(str(sav_amt)),
            date=base_dt.replace(day=25),
            note=f'Monthly savings transfer ({base_dt.strftime("%b %Y")})',
        )
        emergency_goal.current_amount += Decimal(str(sav_amt))

        LoanRepayment.objects.create(
            loan=education_loan,
            amount=Decimal(str(loan_amt)),
            date=base_dt.replace(day=26),
            note=f'Scheduled installment ({base_dt.strftime("%b %Y")})',
        )
        education_loan.remaining_balance = max(
            Decimal('0.00'),
            education_loan.remaining_balance - Decimal(str(loan_amt)),
        )

    emergency_goal.save()
    education_loan.save()

    return {'transactions': tx_count, 'goals': 2, 'loans': 1}


class Command(BaseCommand):
    help = 'Seed a FinTrack demo account (demo / FinTrack2026!) with 6 months of sample records.'

    def add_arguments(self, parser):
        parser.add_argument('--reset', action='store_true', help='Reset existing demo user records first.')

    def handle(self, *args, **options):
        user, created = User.objects.get_or_create(
            username='demo',
            defaults={'email': 'demo@fintrack.local', 'first_name': 'Alex', 'last_name': 'Mugisha'},
        )
        if created:
            user.set_password('FinTrack2026!')
            user.save()

        counts = seed_user_demo_data(user, reset=options['reset'])
        self.stdout.write(
            self.style.SUCCESS(
                f"Demo user 'demo' ready (password: FinTrack2026!). Seeded: {counts}"
            )
        )
