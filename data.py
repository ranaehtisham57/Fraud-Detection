
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline

# Project directory
folder = Path(r"D:\Fraud_Detection")

# Load training files
preprocessor = joblib.load(folder / "preprocessor.joblib")

with open(folder / "feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# Random generator
rng = np.random.default_rng(42)

# Create 20 fake transactions
n_rows = 100
fake_data = {}

# Extract fitted imputation values and feature types
for name, transformer, columns in preprocessor.transformers_:

    if name == "remainder":
        continue

    # Resolve selected feature names
    if isinstance(columns, str):
        selected_columns = [columns]
    elif isinstance(columns, slice):
        selected_columns = feature_columns[columns]
    else:
        selected_columns = list(columns)

        if len(selected_columns) and isinstance(
            selected_columns[0], (bool, np.bool_)
        ):
            selected_columns = [
                col for col, selected in zip(
                    feature_columns, selected_columns
                ) if selected
            ]

    # Find fitted imputer
    imputer = None

    if isinstance(transformer, Pipeline):
        for step in transformer.named_steps.values():
            if hasattr(step, "statistics_"):
                imputer = step
                break

    elif hasattr(transformer, "statistics_"):
        imputer = transformer

    if imputer is None:
        raise ValueError(f"No fitted imputer found for {name}")

    # Determine whether this is the numeric pipeline
    is_numeric = (
        isinstance(transformer, Pipeline)
        and any(
            step.__class__.__name__ == "StandardScaler"
            for step in transformer.named_steps.values()
        )
    )

    # Generate values using training-set imputation statistics
    for column, default in zip(
        selected_columns, imputer.statistics_
    ):

        if is_numeric and pd.api.types.is_number(default):
            center = float(default)

            scale = max(abs(center) * 0.10, 1.0)

            values = rng.normal(
                loc=center,
                scale=scale,
                size=n_rows
            )

            fake_data[column] = values

        else:
            fake_data[column] = [default] * n_rows

# Build DataFrame in exact training feature order
fake_df = pd.DataFrame(fake_data)

fake_df = fake_df[feature_columns]

# Add transaction IDs
fake_df.insert(
    0,
    "TransactionID",
    np.arange(4000000, 4000000 + n_rows)
)

# Save CSV
output_path = folder / "fake_transactions.csv"

fake_df.to_csv(output_path, index=False)

print("Fake CSV generated successfully!")
print("File:", output_path)
print("Rows:", len(fake_df))
print("Features:", len(feature_columns))

print(fake_df.head())
