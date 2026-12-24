
from django.contrib import admin
from .models import (
    Loan,
    LoanRepayment,
    SavingsContribution,
    SavingsGoal,
    Transaction,
    UserProfile,
)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ('user', 'currency', 'max_expense_ratio', 'min_savings_rate', 'max_loan_ratio')


@admin.register(Transaction)
class TransactionAdmin(admin.ModelAdmin):
    list_display = ('user', 'date', 'transaction_type', 'category', 'amount', 'description')
    list_filter = ('transaction_type', 'category', 'date')
    search_fields = ('user__username', 'description')


@admin.register(SavingsGoal)
class SavingsGoalAdmin(admin.ModelAdmin):
    list_display = ('user', 'title', 'current_amount', 'target_amount', 'target_date')


@admin.register(SavingsContribution)
class SavingsContributionAdmin(admin.ModelAdmin):
    list_display = ('goal', 'amount', 'date', 'note')


@admin.register(Loan)
class LoanAdmin(admin.ModelAdmin):
    list_display = ('user', 'title', 'lender', 'remaining_balance', 'total_amount', 'status')
    list_filter = ('status',)


@admin.register(LoanRepayment)
class LoanRepaymentAdmin(admin.ModelAdmin):
    list_display = ('loan', 'amount', 'date', 'note')
