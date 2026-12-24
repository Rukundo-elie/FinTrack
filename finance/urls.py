from django.contrib.auth.views import LogoutView
from django.urls import path

from . import views

app_name = 'finance'

urlpatterns = [
    path('', views.home_view, name='home'),
    path('login/', views.FinTrackLoginView.as_view(), name='login'),
    path('logout/', LogoutView.as_view(), name='logout'),
    path('register/', views.register_view, name='register'),
    path('demo-login/', views.demo_login_view, name='demo_login'),

    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('transactions/', views.transactions_view, name='transactions'),
    path('transactions/<int:pk>/edit/', views.transaction_edit_view, name='transaction_edit'),
    path('transactions/<int:pk>/delete/', views.transaction_delete_view, name='transaction_delete'),

    path('savings-loans/', views.savings_loans_view, name='savings_loans'),
    path('savings/<int:pk>/contribute/', views.add_savings_contribution_view, name='savings_contribute'),
    path('savings/<int:pk>/delete/', views.delete_savings_goal_view, name='savings_delete'),
    path('loans/<int:pk>/repay/', views.add_loan_repayment_view, name='loan_repay'),
    path('loans/<int:pk>/delete/', views.delete_loan_view, name='loan_delete'),

    path('predictions/', views.predictions_view, name='predictions'),
    path('reports/', views.reports_view, name='reports'),
    path('reports/export/', views.export_report_csv, name='reports_export'),
    path('profile/', views.profile_view, name='profile'),

    # JSON APIs
    path('api/summary/', views.api_summary, name='api_summary'),
    path('api/predict/', views.api_predict, name='api_predict'),
    path('api/cluster/', views.api_cluster, name='api_cluster'),
]
