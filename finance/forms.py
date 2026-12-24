from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User

from .models import (
    Loan,
    LoanRepayment,
    SavingsContribution,
    SavingsGoal,
    Transaction,
    UserProfile,
)


class RegisterForm(UserCreationForm):
    email = forms.EmailField(required=True)
    first_name = forms.CharField(max_length=80, required=False)
    last_name = forms.CharField(max_length=80, required=False)

    class Meta:
        model = User
        fields = ('username', 'first_name', 'last_name', 'email', 'password1', 'password2')


class UserAccountForm(forms.ModelForm):
    class Meta:
        model = User
        fields = ('first_name', 'last_name', 'email')


class UserProfileForm(forms.ModelForm):
    class Meta:
        model = UserProfile
        fields = (
            'currency',
            'monthly_income_target',
            'max_expense_ratio',
            'min_savings_rate',
            'max_loan_ratio',
        )


class TransactionForm(forms.ModelForm):
    class Meta:
        model = Transaction
        fields = ('transaction_type', 'category', 'amount', 'date', 'description')
        widgets = {
            'date': forms.DateInput(attrs={'type': 'date'}),
            'description': forms.TextInput(attrs={'placeholder': 'Optional note (e.g., Grocery shopping)'}),
        }

    def clean(self):
        cleaned = super().clean()
        tx_type = cleaned.get('transaction_type')
        category = cleaned.get('category')
        if tx_type and category:
            income_keys = {k for k, _ in Transaction.INCOME_CATEGORY_CHOICES}
            expense_keys = {k for k, _ in Transaction.EXPENSE_CATEGORY_CHOICES}
            if tx_type == Transaction.INCOME and category not in income_keys:
                self.add_error('category', 'Select an income category for an Income transaction.')
            elif tx_type == Transaction.EXPENSE and category not in expense_keys:
                self.add_error('category', 'Select an expense category for an Expense transaction.')
        return cleaned


class SavingsGoalForm(forms.ModelForm):
    class Meta:
        model = SavingsGoal
        fields = ('title', 'target_amount', 'current_amount', 'target_date', 'notes')
        widgets = {
            'target_date': forms.DateInput(attrs={'type': 'date'}),
            'notes': forms.TextInput(attrs={'placeholder': 'Optional goal note'}),
        }


class SavingsContributionForm(forms.ModelForm):
    class Meta:
        model = SavingsContribution
        fields = ('amount', 'date', 'note')
        widgets = {
            'date': forms.DateInput(attrs={'type': 'date'}),
            'note': forms.TextInput(attrs={'placeholder': 'Deposit note'}),
        }


class LoanForm(forms.ModelForm):
    class Meta:
        model = Loan
        fields = ('title', 'lender', 'total_amount', 'remaining_balance', 'monthly_payment', 'due_date')
        widgets = {
            'due_date': forms.DateInput(attrs={'type': 'date'}),
        }

    def clean(self):
        cleaned = super().clean()
        total = cleaned.get('total_amount')
        remaining = cleaned.get('remaining_balance')
        if total is not None and remaining is not None and remaining > total:
            self.add_error('remaining_balance', 'Remaining balance cannot exceed total loan amount.')
        return cleaned


class LoanRepaymentForm(forms.ModelForm):
    class Meta:
        model = LoanRepayment
        fields = ('amount', 'date', 'note')
        widgets = {
            'date': forms.DateInput(attrs={'type': 'date'}),
            'note': forms.TextInput(attrs={'placeholder': 'Repayment note'}),
        }
