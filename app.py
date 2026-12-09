
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 2. LOAD TRAINED MODEL COMPONENTS
# ==========================================

@st.cache_resource
def load_model():

    preprocessor_path = BASE_DIR / "preprocessor.joblib"
    xgb_path = BASE_DIR / "xgboost_model.json"
    columns_path = BASE_DIR / "feature_columns.json"
    info_path = BASE_DIR / "model_info.json"

    # Check required files
    required_files = [
        preprocessor_path,
        xgb_path,
        columns_path,
        info_path
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path.name}"
            )

    # Load preprocessing object
    preprocessor = joblib.load(preprocessor_path)

    # Load XGBoost model
    model = xgb.XGBClassifier()
    model.load_model(str(xgb_path))

    # Load feature columns
    with open(columns_path, "r") as f:
        feature_columns = json.load(f)

    # Load model information
    with open(info_path, "r") as f:
        model_info = json.load(f)

    return preprocessor, model, feature_columns, model_info


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("🛡️ Fraud Detection System")

st.write(
    "An ML-powered application that analyzes financial "
    "transactions and identifies potentially fraudulent activity."
)

st.divider()


# ==========================================
# 4. LOAD MODEL
# ==========================================

try:

    preprocessor, model, feature_columns, model_info = load_model()

    st.success("XGBoost model loaded successfully!")

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# 5. MODEL PERFORMANCE
# ==========================================

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Accuracy",
    f"{model_info['accuracy']:.2f}%"
)

col2.metric(
    "Precision",
    f"{model_info['precision']:.2f}%"
)

col3.metric(
    "Recall",
    f"{model_info['recall']:.2f}%"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "F1 Score",
    f"{model_info['f1_score']:.2f}%"
)

col5.metric(
    "ROC-AUC",
    f"{model_info['roc_auc']:.4f}"
)

col6.metric(
    "PR-AUC",
    f"{model_info['pr_auc']:.4f}"
)

st.caption(
    "These are the recorded evaluation metrics from model training. "
    "They are not recalculated on the uploaded file."
)

st.divider()


# ==========================================
# 6. UPLOAD TRANSACTION DATA
# ==========================================

st.subheader("📁 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing transaction records",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.write("### Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.write("### Dataset Information")

        col1, col2 = st.columns(2)

        col1.metric("Total Transactions", f"{len(df):,}")

        col2.metric("Total Columns", len(df.columns))

        # ==========================================
        # 7. PREPARE INPUT FEATURES
        # ==========================================

        # Preserve transaction IDs if available
        if "TransactionID" in df.columns:
            transaction_ids = df["TransactionID"].copy()
        else:
            transaction_ids = pd.Series(
                np.arange(len(df)),
                name="TransactionID"
            )

        # Preserve actual labels if available
        actual_labels = None

        if "isFraud" in df.columns:
            actual_labels = df["isFraud"].copy()

        # Remove target and ID from model input
        X = df.drop(
            columns=["isFraud", "TransactionID"],
            errors="ignore"
        )

        # Check required features
        missing_features = [
            col for col in feature_columns
            if col not in X.columns
        ]

        if missing_features:

            st.error(
                f"Missing {len(missing_features)} required features."
            )

            st.write("Missing columns:")

            st.write(missing_features)

            st.stop()

        # Keep only training features in exact training order
        X = X[feature_columns]

        st.write("### Prediction Settings")

        threshold = st.slider(
            "Fraud classification threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help=(
                "Transactions with fraud probability equal to or "
                "above this threshold are classified as fraud."
            )
        )

        # ==========================================
        # 8. PREDICTION
        # ==========================================

        if st.button(
            "🔍 Analyze Transactions",
            type="primary",
            use_container_width=True
        ):

            predictions_list = []
            probabilities_list = []

            batch_size = 5000

            total_batches = (
                len(X) + batch_size - 1
            ) // batch_size

            progress_bar = st.progress(0)

            status_text = st.empty()

            for batch_number, start in enumerate(
                range(0, len(X), batch_size)
            ):

                end = min(start + batch_size, len(X))

                batch = X.iloc[start:end]

                # Apply fitted preprocessing
                processed_batch = preprocessor.transform(batch)

                # Get fraud probabilities
                probabilities = model.predict_proba(
                    processed_batch
                )[:, 1]

                # Apply selected threshold
                predictions = (
                    probabilities >= threshold
                ).astype(int)

                predictions_list.extend(predictions.tolist())

                probabilities_list.extend(
                    probabilities.tolist()
                )

                progress_bar.progress(
                    (batch_number + 1) / total_batches
                )

                status_text.write(
                    f"Analyzing batch {batch_number + 1} "
                    f"of {total_batches}..."
                )

            # ==========================================
            # 9. BUILD RESULTS
            # ==========================================

            predictions = np.array(predictions_list)

            probabilities = np.array(probabilities_list)

            results = pd.DataFrame({

                "TransactionID": transaction_ids.values,

                "Fraud_Probability": probabilities,

                "Prediction": predictions,

                "Fraud_Status": np.where(
                    predictions == 1,
                    "Fraudulent",
                    "Legitimate"
                )

            })

            # Include actual labels if supplied
            if actual_labels is not None:
                results["Actual_Label"] = actual_labels.values

            status_text.empty()

            st.success("Transaction analysis completed!")

            # ==========================================
            # 10. DISPLAY SUMMARY
            # ==========================================

            st.subheader("📈 Prediction Summary")

            total_transactions = len(results)

            fraud_count = int(predictions.sum())

            legitimate_count = (
                total_transactions - fraud_count
            )

            fraud_percentage = (
                fraud_count / total_transactions * 100
                if total_transactions > 0 else 0
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                f"{total_transactions:,}"
            )

            col2.metric(
                "Fraudulent Transactions",
                f"{fraud_count:,}"
            )

            col3.metric(
                "Legitimate Transactions",
                f"{legitimate_count:,}"
            )

            st.metric(
                "Fraud Detection Rate",
                f"{fraud_percentage:.2f}%"
            )

            # ==========================================
            # 11. VISUALIZATION
            # ==========================================

            st.subheader("📊 Transaction Distribution")

            chart_data = pd.DataFrame({

                "Transaction Type": [
                    "Fraudulent",
                    "Legitimate"
                ],

                "Count": [
                    fraud_count,
                    legitimate_count
                ]

            })

            st.bar_chart(
                chart_data.set_index("Transaction Type")
            )

            # ==========================================
            # 12. RESULTS TABLE
            # ==========================================

            st.subheader("📋 Detailed Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            # ==========================================
            # 13. EVALUATION IF ACTUAL LABELS EXIST
            # ==========================================

            if actual_labels is not None:

                y_true = pd.to_numeric(
                    actual_labels,
                    errors="coerce"
                )

                if y_true.notna().all() and set(y_true.unique()).issubset({0, 1}):

                    y_true = y_true.astype(int)

                    st.subheader("🎯 Evaluation on Uploaded Labels")

                    st.caption(
                        "These metrics are calculated on the uploaded "
                        "dataset, provided it contains actual isFraud labels."
                    )

                    eval_col1, eval_col2, eval_col3, eval_col4 = (
                        st.columns(4)
                    )

                    eval_col1.metric(
                        "Accuracy",
                        f"{accuracy_score(y_true, predictions) * 100:.2f}%"
                    )

                    eval_col2.metric(
                        "Precision",
                        f"{precision_score(y_true, predictions, zero_division=0) * 100:.2f}%"
                    )

                    eval_col3.metric(
                        "Recall",
                        f"{recall_score(y_true, predictions, zero_division=0) * 100:.2f}%"
                    )

                    eval_col4.metric(
                        "F1 Score",
                        f"{f1_score(y_true, predictions, zero_division=0) * 100:.2f}%"
                    )

                    if len(np.unique(y_true)) == 2:

                        st.write(
                            "ROC-AUC:",
                            round(
                                roc_auc_score(
                                    y_true,
                                    probabilities
                                ),
                                4
                            )
                        )

                        st.write(
                            "PR-AUC:",
                            round(
                                average_precision_score(
                                    y_true,
                                    probabilities
                                ),
                                4
                            )
                        )

                else:

                    st.warning(
                        "Actual labels must contain only 0 and 1 "
                        "to calculate evaluation metrics."
                    )

            # ==========================================
            # 14. DOWNLOAD RESULTS
            # ==========================================

            st.subheader("⬇️ Download Predictions")

            csv_data = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Results (CSV)",
                data=csv_data,
                file_name="fraud_detection_results.csv",
                mime="text/csv",
                use_container_width=True
            )

    except Exception as e:

        st.error(
            f"An error occurred while processing the dataset: {e}"
        )

st.divider()

st.caption(
    "Fraud Detection System | Powered by Python, "
    "Scikit-learn, XGBoost and Streamlit"
)
