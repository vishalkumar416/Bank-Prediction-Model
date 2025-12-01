import pandas as pd
import numpy as np

def rule_based_next_month(df_last_month):
    # Expect df_last_month to be daily data for the most recent month
    out = {}

    days = df_last_month["date"].nunique()
    if days == 0:
        days = 30

    avg_new = df_last_month["new_customers_count"].mean()
    avg_churn = df_last_month["churned_customers_count"].mean()
    avg_spend = df_last_month["marketing_spend"].mean()

    # crude trend proxy: compare first half vs second half
    mid = int(len(df_last_month) / 2)
    first_half = df_last_month.iloc[:mid]
    second_half = df_last_month.iloc[mid:]
    if len(first_half) == 0:
        first_half = df_last_month
        second_half = df_last_month

    new_trend = (second_half["new_customers_count"].mean() -
                 first_half["new_customers_count"].mean())
    churn_trend = (second_half["churned_customers_count"].mean() -
                   first_half["churned_customers_count"].mean())

    # If marketing spend is high, boost new customers
    if avg_spend > df_last_month["marketing_spend"].median():
        avg_new = avg_new * 1.08

    # If holidays are many, increase churn slightly
    holiday_days = df_last_month["is_holiday"].sum()
    if holiday_days >= 2:
        avg_churn = avg_churn * 1.05

    # Apply simple trend continuation
    avg_new = avg_new + new_trend * 0.5
    avg_churn = avg_churn + churn_trend * 0.4

    total_new_next_month = int(round(avg_new * 30))
    total_churn_next_month = int(round(avg_churn * 30))

    out["pred_new_customers"] = total_new_next_month
    out["pred_churned_customers"] = total_churn_next_month

    # Collections
    fees = df_last_month["historical_fee_amount"].sum()
    deposits = df_last_month["historical_deposit_inflow"].sum()
    loans = df_last_month["expected_loan_collection"].sum()

    # Competitor rate effect
    rate_diff = (df_last_month["interest_rate_savings"] -
                 df_last_month["competitor_rate"]).mean()
    if rate_diff < 0:
        deposits = deposits * 0.97
    else:
        deposits = deposits * 1.03

    # Credit score effect
    if "customer_credit_score" in df_last_month.columns:
        cs = df_last_month["customer_credit_score"].mean()
        if cs < 660:
            loans = loans * 0.96
        elif cs > 720:
            loans = loans * 1.03

    out["pred_fees_sum"] = float(round(fees * 1.01, 2))
    out["pred_deposits_sum"] = float(round(deposits, 2))
    out["pred_loans_sum"] = float(round(loans, 2))

    # Transactions
    counts_cols = [
        "upi_transaction_count", "cash_withdrawal_count",
        "cash_deposit_count", "bank_transfer_count",
        "card_transaction_count"
    ]
    values_cols = [
        "upi_transaction_value", "cash_withdrawal_value",
        "cash_deposit_value", "bank_transfer_value",
        "card_transaction_value"
    ]

    txn_counts, txn_values = {}, {}

    for c in counts_cols:
        total = df_last_month[c].sum()
        weekend_days = (df_last_month["day_of_week"].isin([5, 6])).sum()
        if weekend_days > 8:
            total = total * 1.02
        txn_counts[c] = int(round(total))

    for c in values_cols:
        total = df_last_month[c].sum()
        txn_values[c] = float(round(total * 1.01, 2))

    out["txn_counts"] = txn_counts
    out["txn_values"] = txn_values

    return out
