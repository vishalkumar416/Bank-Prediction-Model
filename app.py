import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from utils import rule_based_next_month

st.set_page_config(page_title="Bank Prediction App", layout="wide")

st.title("🏦 Bank Prediction App")

# --- SECTION FOR SAMPLE DATA HYPERLINK ---
st.write("Upload last 1 month of daily data (CSV). Choose **Rule-based (if/else)** or **Quick ML**.")

st.info("Don't have a file? Download a sample dataset here to test the project:")

st.markdown("[**📥 Download Sample CSV Data**](https://drive.google.com/drive/folders/1rwHzy7VwkK6CvqXiRoHT1N3G9cPsHOLx?usp=sharing)")

mode = st.radio("Mode", ["Rule-based (if/else)", "Quick ML"], index=0)
uploaded = st.file_uploader("CSV file", type=["csv"])


def add_lags(d, cols, max_lag):
    for c in cols:
        for L in range(1, max_lag + 1):
            d[c + "_lag" + str(L)] = d[c].shift(L)
    return d


if uploaded is not None:
    df = pd.read_csv(uploaded, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    st.write("Preview:", df.tail(5))

    last_month_start = df["date"].max() - pd.Timedelta(days=29)
    df_last_month = df[df["date"] >= last_month_start].copy()
    if len(df_last_month) == 0:
        st.warning("Your file seems to have no data in the last 30 days. Please check the 'date' column.")
    else:
        # ---------------- Rule-based ----------------
        if mode == "Rule-based (if/else)":
            res = rule_based_next_month(df_last_month)
            st.subheader("Forecast (Rule-based) for Next 30 Days")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Predicted New Customers", res["pred_new_customers"])
            with c2:
                st.metric("Predicted Churned Customers", res["pred_churned_customers"])
            with c3:
                st.metric("Net Change", res["pred_new_customers"] - res["pred_churned_customers"])

            st.write("### Predicted Collections (Sum over Next Month)")
            st.write({
                "Fees": res["pred_fees_sum"],
                "Deposits": res["pred_deposits_sum"],
                "Loan Collections": res["pred_loans_sum"]
            })

            st.write("### Predicted Transaction Counts (Sum)")
            st.json(res["txn_counts"])

            st.write("### Predicted Transaction Values (Sum)")
            st.json(res["txn_values"])

        # ---------------- Quick ML ----------------
        else:
            try:
                st.write("Training Quick ML models...")

                # Prepare feature columns (adjust based on your actual CSV columns)
                feature_cols = [col for col in df.columns if
                                col not in ['date'] and df[col].dtype in ['int64', 'float64']]

                if len(feature_cols) == 0:
                    st.error("No numeric columns found for ML training. Please check your CSV format.")
                else:
                    # Add lag features
                    df_ml = df.copy()
                    df_ml = add_lags(df_ml, feature_cols, max_lag=3)

                    # Define target columns (adjust based on your actual data structure)
                    target_cols = {
                        "new_customers": "new_customers" if "new_customers" in df.columns else feature_cols[0],
                        "churned_customers": "churned_customers" if "churned_customers" in df.columns else feature_cols[
                            1] if len(feature_cols) > 1 else feature_cols[0],
                        "fees": "fees" if "fees" in df.columns else feature_cols[2] if len(feature_cols) > 2 else
                        feature_cols[0],
                        "deposits": "deposits" if "deposits" in df.columns else feature_cols[3] if len(
                            feature_cols) > 3 else feature_cols[0],
                        "loans": "loans" if "loans" in df.columns else feature_cols[4] if len(feature_cols) > 4 else
                        feature_cols[0]
                    }

                    # Transaction counts and values (example structure)
                    txn_count_cols = [col for col in df.columns if 'count' in col.lower()]
                    txn_value_cols = [col for col in df.columns if 'value' in col.lower() or 'amount' in col.lower()]

                    if len(txn_count_cols) == 0:
                        txn_count_cols = feature_cols[:3]  # Use first 3 features as example
                    if len(txn_value_cols) == 0:
                        txn_value_cols = feature_cols[-3:] if len(
                            feature_cols) >= 3 else feature_cols  # Use last 3 features as example

                    target_sets = {
                        "txn_counts": txn_count_cols,
                        "txn_values": txn_value_cols
                    }

                    # Prepare training data
                    df_train = df_ml.dropna()

                    if len(df_train) < 5:
                        st.error("Not enough data for ML training. Need at least 5 complete rows.")
                    else:
                        # Feature columns with lags
                        feature_cols_with_lags = [col for col in df_train.columns if
                                                  col not in ['date'] + list(target_cols.values()) and df_train[
                                                      col].dtype in ['int64', 'float64']]

                        X = df_train[feature_cols_with_lags].values

                        # Handle missing values
                        imputer = SimpleImputer(strategy='mean')
                        X = imputer.fit_transform(X)

                        # Scale features
                        scaler = StandardScaler()
                        X = scaler.fit_transform(X)

                        # Train models
                        models = {}

                        # Train customer models
                        for target_name, target_col in target_cols.items():
                            if target_col in df_train.columns:
                                y = df_train[target_col].values
                                model = RandomForestRegressor(n_estimators=50, random_state=42)
                                model.fit(X, y)
                                models[target_name] = model

                        # Train transaction count models
                        txn_count_models = []
                        for col in target_sets["txn_counts"]:
                            if col in df_train.columns:
                                y = df_train[col].values
                                model = RandomForestRegressor(n_estimators=50, random_state=42)
                                model.fit(X, y)
                                txn_count_models.append(model)

                        # Train transaction value models
                        txn_value_models = []
                        for col in target_sets["txn_values"]:
                            if col in df_train.columns:
                                y = df_train[col].values
                                model = RandomForestRegressor(n_estimators=50, random_state=42)
                                model.fit(X, y)
                                txn_value_models.append(model)

                        # Prepare last observation for prediction
                        df_last_with_lags = add_lags(df.copy(), feature_cols, max_lag=3)
                        last_row = df_last_with_lags.iloc[-1]
                        x_last = []

                        for col in feature_cols_with_lags:
                            if col in last_row:
                                x_last.append(last_row[col])
                            else:
                                x_last.append(0.0)

                        x_last = np.array(x_last).reshape(1, -1)
                        x_last = imputer.transform(x_last)
                        x_last = scaler.transform(x_last)

                        # Make predictions
                        pred_new_daily = models.get("new_customers", RandomForestRegressor()).predict(x_last)[
                            0] if "new_customers" in models else np.mean(
                            [last_row[col] for col in feature_cols[:2] if col in last_row])
                        pred_churn_daily = models.get("churned_customers", RandomForestRegressor()).predict(x_last)[
                            0] if "churned_customers" in models else np.mean(
                            [last_row[col] for col in feature_cols[1:3] if col in last_row])

                        pred_new = int(round(max(0, pred_new_daily * 30)))
                        pred_churn = int(round(max(0, pred_churn_daily * 30)))

                        # Predict collections
                        pred_fees = float(models.get("fees", RandomForestRegressor()).predict(x_last)[
                                              0]) * 30.0 if "fees" in models else np.mean(
                            [last_row[col] for col in feature_cols[2:4] if col in last_row]) * 30.0
                        pred_deposits = float(models.get("deposits", RandomForestRegressor()).predict(x_last)[
                                                  0]) * 30.0 if "deposits" in models else np.mean(
                            [last_row[col] for col in feature_cols[3:5] if col in last_row]) * 30.0
                        pred_loans = float(models.get("loans", RandomForestRegressor()).predict(x_last)[
                                               0]) * 30.0 if "loans" in models else np.mean(
                            [last_row[col] for col in feature_cols[4:6] if col in last_row]) * 30.0

                        # Predict transaction counts and values
                        counts = [model.predict(x_last)[0] if model else 0 for model in txn_count_models]
                        values = [model.predict(x_last)[0] if model else 0 for model in txn_value_models]

                        # Display predictions
                        st.subheader("Forecast (Quick ML) for Next 30 Days")
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Predicted New Customers", pred_new)
                        with c2:
                            st.metric("Predicted Churned Customers", pred_churn)
                        with c3:
                            st.metric("Net Change", pred_new - pred_churn)

                        st.write("### Predicted Collections (Sum over Next Month)")
                        st.write({
                            "Fees": round(pred_fees, 2),
                            "Deposits": round(pred_deposits, 2),
                            "Loan Collections": round(pred_loans, 2)
                        })

                        counts_sum = {target_sets["txn_counts"][i]: int(round(max(0.0, counts[i]) * 30.0)) for i in
                                      range(len(counts))}
                        values_sum = {target_sets["txn_values"][i]: float(round(max(0.0, values[i]) * 30.0, 2)) for i in
                                      range(len(values))}

                        st.write("### Predicted Transaction Counts (Sum)")
                        st.json(counts_sum)
                        st.write("### Predicted Transaction Values (Sum)")
                        st.json(values_sum)

            except Exception as e:
                st.error(f"Error in ML training/prediction: {str(e)}")
                st.write("Please check your CSV format and ensure it has the required columns.")

else:
    st.info("Please upload your last 1 month CSV to get predictions. See README for required columns.")
