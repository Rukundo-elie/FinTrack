from decimal import Decimal
from django.contrib.auth.models import User
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models.signals import post_save
from django.dispatch import receiver
from django.utils import timezone


EXPENSE_CATEGORY_KEYS = (
    'food',
    'transport',
    'housing',
    'education',
    'healthcare',
    'entertainment',
    'utilities',
    'other_expenses',
)


class UserProfile(models.Model):
    """Stores user-specific FinTrack preferences and budgeting rule thresholds."""

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    currency = models.CharField(max_length=10, default='RWF')
    monthly_income_target = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        default=Decimal('0.00'),
        validators=[MinValueValidator(Decimal('0.00'))],
    )
    max_expense_ratio = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        default=Decimal('80.00'),
        validators=[MinValueValidator(Decimal('1.00')), MaxValueValidator(Decimal('100.00'))],
        help_text='Maximum acceptable expense-to-income percentage.',
    )
    min_savings_rate = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        default=Decimal('10.00'),
        validators=[MinValueValidator(Decimal('0.00')), MaxValueValidator(Decimal('100.00'))],
        help_text='Minimum target savings percentage of income.',
    )
    max_loan_ratio = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        default=Decimal('25.00'),
        validators=[MinValueValidator(Decimal('1.00')), MaxValueValidator(Decimal('100.00'))],
        help_text='Maximum acceptable loan repayment percentage of income.',
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Profile({self.user.username})"


@receiver(post_save, sender=User)
def ensure_user_profile(sender, instance, created, **kwargs):
    if created:
        UserProfile.objects.get_or_create(user=instance)


class Transaction(models.Model):
    """Personal income or expense record categorized for summaries and ML aggregation."""

    INCOME = 'INCOME'
    EXPENSE = 'EXPENSE'
    TYPE_CHOICES = [
        (INCOME, 'Income'),
        (EXPENSE, 'Expense'),
    ]

    INCOME_CATEGORY_CHOICES = [
        ('salary', 'Salary / Wages'),
        ('freelance', 'Freelance / Side Income'),
        ('business', 'Business Income'),
        ('other_income', 'Other Income'),
    ]

    EXPENSE_CATEGORY_CHOICES = [
        ('food', 'Food'),
        ('transport', 'Transport'),
        ('housing', 'Housing'),
        ('education', 'Education'),
        ('healthcare', 'Healthcare'),
        ('entertainment', 'Entertainment'),
        ('utilities', 'Utilities'),
        ('other_expenses', 'Other Expenses'),
    ]

    CATEGORY_CHOICES = INCOME_CATEGORY_CHOICES + EXPENSE_CATEGORY_CHOICES

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='transactions')
    transaction_type = models.CharField(max_length=10, choices=TYPE_CHOICES)
    category = models.CharField(max_length=30, choices=CATEGORY_CHOICES)
    amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.01'))],
    )
    date = models.DateField(default=timezone.localdate)
    description = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-date', '-created_at']

    def __str__(self):
        return f"{self.transaction_type} | {self.category} | {self.amount}"


class SavingsGoal(models.Model):
    """User-defined savings target and accumulated progress."""

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='savings_goals')
    title = models.CharField(max_length=120)
    target_amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.01'))],
    )
    current_amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        default=Decimal('0.00'),
        validators=[MinValueValidator(Decimal('0.00'))],
    )
    target_date = models.DateField(null=True, blank=True)
    notes = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    @property
    def progress_percent(self):
        if self.target_amount <= 0:
            return 0.0
        pct = (float(self.current_amount) / float(self.target_amount)) * 100.0
        return round(min(100.0, pct), 1)

    @property
    def remaining_amount(self):
        return max(Decimal('0.00'), self.target_amount - self.current_amount)

    def __str__(self):
        return f"{self.title} ({self.current_amount}/{self.target_amount})"


class SavingsContribution(models.Model):
    """Individual deposit made toward a SavingsGoal."""

    goal = models.ForeignKey(SavingsGoal, on_delete=models.CASCADE, related_name='contributions')
    amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.01'))],
    )
    date = models.DateField(default=timezone.localdate)
    note = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-date', '-created_at']

    def __str__(self):
        return f"{self.goal.title}: +{self.amount}"


class Loan(models.Model):
    """Personal loan record with remaining balance tracking."""

    ACTIVE = 'ACTIVE'
    PAID_OFF = 'PAID_OFF'
    STATUS_CHOICES = [
        (ACTIVE, 'Active'),
        (PAID_OFF, 'Paid Off'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='loans')
    title = models.CharField(max_length=120)
    lender = models.CharField(max_length=120, blank=True)
    total_amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.01'))],
    )
    remaining_balance = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.00'))],
    )
    monthly_payment = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        default=Decimal('0.00'),
        validators=[MinValueValidator(Decimal('0.00'))],
    )
    due_date = models.DateField(null=True, blank=True)
    status = models.CharField(max_length=15, choices=STATUS_CHOICES, default=ACTIVE)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['status', '-created_at']

    @property
    def paid_amount(self):
        return max(Decimal('0.00'), self.total_amount - self.remaining_balance)

    @property
    def progress_percent(self):
        if self.total_amount <= 0:
            return 0.0
        pct = (float(self.paid_amount) / float(self.total_amount)) * 100.0
        return round(min(100.0, pct), 1)

    def __str__(self):
        return f"{self.title} ({self.remaining_balance} remaining)"


class LoanRepayment(models.Model):
    """Individual repayment record against a Loan."""

    loan = models.ForeignKey(Loan, on_delete=models.CASCADE, related_name='repayments')
    amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        validators=[MinValueValidator(Decimal('0.01'))],
    )
    date = models.DateField(default=timezone.localdate)
    note = models.CharField(max_length=200, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-date', '-created_at']

    def __str__(self):
        return f"{self.loan.title}: -{self.amount}"
