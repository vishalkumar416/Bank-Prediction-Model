import pandas as pd
import numpy as np

# ----------------------------
# Dataset 1: Quick ML Dataset
# ----------------------------
def generate_quickml_dataset(rows=5000):
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=rows, freq="H")  # hourly transactions

    data = {
        "date": dates,
        "amount": np.random.randint(100, 5000, size=rows),
        "transaction_type": np.random.choice(["credit", "debit"], size=rows),
        "transaction_mode": np.random.choice(["ATM", "online", "branch", "card", "UPI"], size=rows),
        "customer_id": np.random.randint(1000, 1100, size=rows)  # 100 customers
    }

    df = pd.DataFrame(data)
    df.to_csv("quickml_dataset.csv", index=False)
    print("✅ Quick ML dataset saved as quickml_dataset.csv")
    return df


# ----------------------------
# Dataset 2: Rule-Based Dataset
# ----------------------------
def generate_rulebased_dataset(rows=60):  # daily data (2 months)
    np.random.seed(42)
    dates = pd.date_range("2024-07-01", periods=rows, freq="D")

    data = {
        "date": dates,
        "day_of_week": dates.dayofweek,
        "new_customers_count": np.random.randint(5, 20, size=rows),
        "churned_customers_count": np.random.randint(1, 10, size=rows),
        "marketing_spend": np.random.randint(1000, 5000, size=rows),
        "is_holiday": np.random.choice([0, 1], size=rows, p=[0.9, 0.1]),

        "historical_fee_amount": np.random.randint(1000, 5000, size=rows),
        "historical_deposit_inflow": np.random.randint(20000, 50000, size=rows),
        "expected_loan_collection": np.random.randint(5000, 20000, size=rows),

        "interest_rate_savings": np.random.uniform(3.0, 7.0, size=rows),
        "competitor_rate": np.random.uniform(3.0, 7.0, size=rows),
        "customer_credit_score": np.random.randint(600, 780, size=rows),

        "upi_transaction_count": np.random.randint(100, 500, size=rows),
        "cash_withdrawal_count": np.random.randint(50, 200, size=rows),
        "cash_deposit_count": np.random.randint(30, 150, size=rows),
        "bank_transfer_count": np.random.randint(40, 180, size=rows),
        "card_transaction_count": np.random.randint(80, 300, size=rows),

        "upi_transaction_value": np.random.randint(50000, 200000, size=rows),
        "cash_withdrawal_value": np.random.randint(20000, 80000, size=rows),
        "cash_deposit_value": np.random.randint(25000, 90000, size=rows),
        "bank_transfer_value": np.random.randint(30000, 100000, size=rows),
        "card_transaction_value": np.random.randint(40000, 120000, size=rows),
    }

    df = pd.DataFrame(data)
    df.to_csv("rulebased_dataset.csv", index=False)
    print("✅ Rule-Based dataset saved as rulebased_dataset.csv")
    return df


# ----------------------------
# Main Runner
# ----------------------------
if __name__ == "__main__":
    quickml_df = generate_quickml_dataset()
    rulebased_df = generate_rulebased_dataset()

    print("\nPreview Quick ML dataset:")
    print(quickml_df.head())

    print("\nPreview Rule-Based dataset:")
    print(rulebased_df.head())
