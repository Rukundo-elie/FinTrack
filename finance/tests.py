import json
from datetime import date
from decimal import Decimal

from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from finance.models import (
    Loan,
    LoanRepayment,
    SavingsContribution,
    SavingsGoal,
    Transaction,
    UserProfile,
)
from finance.services import get_user_dashboard_context


class FinTrackApplicationTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username='alice',
            email='alice@example.com',
            password='StrongPassword123!',
        )
        self.other_user = User.objects.create_user(
            username='bob',
            email='bob@example.com',
            password='StrongPassword123!',
        )

    def _seed_sample_month(self, user):
        Transaction.objects.create(
            user=user,
            transaction_type=Transaction.INCOME,
            category='salary',
            amount=Decimal('450000.00'),
            date=date(2026, 12, 1),
            description='December salary',
        )
        Transaction.objects.create(
            user=user,
            transaction_type=Transaction.EXPENSE,
            category='housing',
            amount=Decimal('100000.00'),
            date=date(2026, 12, 3),
            description='Rent',
        )
        Transaction.objects.create(
            user=user,
            transaction_type=Transaction.EXPENSE,
            category='food',
            amount=Decimal('80000.00'),
            date=date(2026, 12, 5),
            description='Groceries',
        )

    def test_profile_created_automatically(self):
        self.assertTrue(UserProfile.objects.filter(user=self.user).exists())

    def test_unauthenticated_redirects_and_api_401(self):
        res = self.client.get(reverse('finance:dashboard'))
        self.assertEqual(res.status_code, 302)

        for url_name, method in (
            ('finance:api_summary', 'get'),
            ('finance:api_predict', 'post'),
            ('finance:api_cluster', 'post'),
        ):
            fn = getattr(self.client, method)
            api_res = fn(reverse(url_name))
            self.assertEqual(api_res.status_code, 401)

    def test_registration_and_demo_login(self):
        res = self.client.post(reverse('finance:register'), {
            'username': 'charlie',
            'first_name': 'Charlie',
            'last_name': 'K',
            'email': 'charlie@example.com',
            'password1': 'ComplexPass987!',
            'password2': 'ComplexPass987!',
        })
        self.assertRedirects(res, reverse('finance:dashboard'))
        self.assertTrue(User.objects.filter(username='charlie').exists())

        self.client.logout()
        demo_res = self.client.post(reverse('finance:demo_login'))
        self.assertRedirects(demo_res, reverse('finance:dashboard'))

    def test_transaction_validation_and_crud(self):
        self.client.force_login(self.user)

        # Mismatched category for EXPENSE must fail validation
        bad_res = self.client.post(reverse('finance:transactions'), {
            'transaction_type': Transaction.EXPENSE,
            'category': 'salary',
            'amount': '5000',
            'date': '2026-12-10',
        })
        self.assertEqual(bad_res.status_code, 200)
        self.assertEqual(Transaction.objects.filter(user=self.user).count(), 0)

        # Negative amount must fail validation
        neg_res = self.client.post(reverse('finance:transactions'), {
            'transaction_type': Transaction.EXPENSE,
            'category': 'food',
            'amount': '-100',
            'date': '2026-12-10',
        })
        self.assertEqual(neg_res.status_code, 200)
        self.assertEqual(Transaction.objects.filter(user=self.user).count(), 0)

        # Valid creation
        ok_res = self.client.post(reverse('finance:transactions'), {
            'transaction_type': Transaction.EXPENSE,
            'category': 'food',
            'amount': '25000.00',
            'date': '2026-12-10',
            'description': 'Market groceries',
        })
        self.assertRedirects(ok_res, reverse('finance:transactions'))
        tx = Transaction.objects.get(user=self.user)
        self.assertEqual(tx.amount, Decimal('25000.00'))

        # Edit
        edit_res = self.client.post(reverse('finance:transaction_edit', args=[tx.pk]), {
            'transaction_type': Transaction.EXPENSE,
            'category': 'food',
            'amount': '30000.00',
            'date': '2026-12-10',
            'description': 'Updated groceries',
        })
        self.assertRedirects(edit_res, reverse('finance:transactions'))
        tx.refresh_from_db()
        self.assertEqual(tx.amount, Decimal('30000.00'))

        # Delete
        del_res = self.client.post(reverse('finance:transaction_delete', args=[tx.pk]))
        self.assertRedirects(del_res, reverse('finance:transactions'))
        self.assertEqual(Transaction.objects.filter(user=self.user).count(), 0)

    def test_cross_user_isolation(self):
        bob_tx = Transaction.objects.create(
            user=self.other_user,
            transaction_type=Transaction.EXPENSE,
            category='food',
            amount=Decimal('15000.00'),
            date=date(2026, 12, 1),
        )
        self.client.force_login(self.user)
        res_edit = self.client.get(reverse('finance:transaction_edit', args=[bob_tx.pk]))
        res_del = self.client.post(reverse('finance:transaction_delete', args=[bob_tx.pk]))
        self.assertEqual(res_edit.status_code, 404)
        self.assertEqual(res_del.status_code, 404)

    def test_savings_goal_and_loan_repayment_updates(self):
        self.client.force_login(self.user)

        self.client.post(reverse('finance:savings_loans'), {
            'action': 'create_goal',
            'goal-title': 'Emergency Fund',
            'goal-target_amount': '100000.00',
            'goal-current_amount': '20000.00',
        })
        goal = SavingsGoal.objects.get(user=self.user)
        self.client.post(reverse('finance:savings_contribute', args=[goal.pk]), {
            'amount': '30000.00',
            'date': '2026-12-12',
            'note': 'Bonus deposit',
        })
        goal.refresh_from_db()
        self.assertEqual(goal.current_amount, Decimal('50000.00'))
        self.assertEqual(goal.progress_percent, 50.0)
        self.assertEqual(SavingsContribution.objects.filter(goal=goal).count(), 1)

        self.client.post(reverse('finance:savings_loans'), {
            'action': 'create_loan',
            'loan-title': 'Equipment Loan',
            'loan-lender': 'Bank',
            'loan-total_amount': '60000.00',
            'loan-remaining_balance': '60000.00',
            'loan-monthly_payment': '30000.00',
        })
        loan = Loan.objects.get(user=self.user)
        self.client.post(reverse('finance:loan_repay', args=[loan.pk]), {
            'amount': '60000.00',
            'date': '2026-12-15',
            'note': 'Full payoff',
        })
        loan.refresh_from_db()
        self.assertEqual(loan.remaining_balance, Decimal('0.00'))
        self.assertEqual(loan.status, Loan.PAID_OFF)
        self.assertEqual(LoanRepayment.objects.filter(loan=loan).count(), 1)

    def test_dashboard_predictions_reports_and_csv_export(self):
        self._seed_sample_month(self.user)
        self.client.force_login(self.user)

        for url_name in ('finance:dashboard', 'finance:predictions', 'finance:reports', 'finance:profile'):
            res = self.client.get(reverse(url_name))
            self.assertEqual(res.status_code, 200)

        ctx = get_user_dashboard_context(self.user)
        self.assertTrue(ctx['ml']['has_activity'])
        self.assertGreater(ctx['ml']['predicted_expenses'], 0)
        self.assertIn(ctx['ml']['cluster_id'], (0, 1, 2))

        csv_res = self.client.get(reverse('finance:reports_export'))
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn('text/csv', csv_res['Content-Type'])
        self.assertIn('2026-12', csv_res.content.decode('utf-8'))

    def test_api_endpoints_valid_and_invalid_inputs(self):
        self._seed_sample_month(self.user)
        self.client.force_login(self.user)

        sum_res = self.client.get(reverse('finance:api_summary'))
        self.assertEqual(sum_res.status_code, 200)
        sum_data = sum_res.json()
        self.assertEqual(sum_data['active_month']['income'], 450000.0)
        self.assertIn('predicted_expenses', sum_data['ml'])

        pred_res = self.client.post(
            reverse('finance:api_predict'),
            data=json.dumps({
                'month_index': 24,
                'income': 300000,
                'total_expenses': 200000,
                'loan_repayment': 20000,
                'savings': 80000,
            }),
            content_type='application/json',
        )
        self.assertEqual(pred_res.status_code, 200)
        pred_data = pred_res.json()
        self.assertGreater(pred_data['predicted_expenses'], 0)
        self.assertIn(pred_data['cluster_id'], (0, 1, 2))

        bad_pred = self.client.post(
            reverse('finance:api_predict'),
            data=json.dumps({'income': -50, 'total_expenses': 100}),
            content_type='application/json',
        )
        self.assertEqual(bad_pred.status_code, 400)

        clust_res = self.client.post(
            reverse('finance:api_cluster'),
            data=json.dumps({
                'income': 400000,
                'total_expenses': 200000,
                'loan_repayment': 10000,
                'savings': 120000,
                'categories': {'food': 60000, 'housing': 60000, 'transport': 30000},
            }),
            content_type='application/json',
        )
        self.assertEqual(clust_res.status_code, 200)
        self.assertIn(clust_res.json()['cluster_id'], (0, 1, 2))

        bad_clust = self.client.post(
            reverse('finance:api_cluster'),
            data=json.dumps({'income': 0, 'total_expenses': 1000}),
            content_type='application/json',
        )
        self.assertEqual(bad_clust.status_code, 400)

    def test_custom_budget_rule_thresholds(self):
        self._seed_sample_month(self.user)
        profile = self.user.profile
        profile.max_expense_ratio = Decimal('30.00')
        profile.save()
        ctx = get_user_dashboard_context(self.user)
        titles = [r['title'] for r in ctx['ml']['recommendations']]
        self.assertIn('High expense-to-income ratio', titles)
