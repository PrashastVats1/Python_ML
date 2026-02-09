import joblib
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

# === Load saved pipeline ===
pipeline = joblib.load("models/titanic_pipeline.pkl")  # Update if using versioning
required_columns = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

# === Helper: Validate input ===
def validate_input(df):
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    return df[required_columns]

# === Single prediction ===
def predict_single(input_dict):
    df = pd.DataFrame([input_dict])
    df = validate_input(df)
    pred = pipeline.predict(df)[0]
    prob = pipeline.predict_proba(df)[0][1]
    return {"prediction": int(pred), "probability": float(round(prob, 4))}

# === Batch prediction ===
def predict_batch(input_csv_path, output_csv_path=None):
    df = pd.read_csv(input_csv_path)
    df = validate_input(df)
    df["prediction"] = pipeline.predict(df)
    df["probability"] = pipeline.predict_proba(df)[:, 1]
    if output_csv_path:
        df.to_csv(output_csv_path, index=False)
        print(f"✅ Output saved to: {output_csv_path}")
    return df[["prediction", "probability"]]

# === CLI Test Entry ===
if __name__ == "__main__":
    # EXAMPLE: single dict input
    sample = {
        "Pclass": 3,
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
    print("\n🔍 Single Prediction Example:")
    print(json.dumps(predict_single(sample), indent=2))

    # EXAMPLE: batch CSV input
    input_file = "batch_inputs.csv"     # CSV file with proper columns
    output_file = "batch_output.csv"
    if os.path.exists(input_file):
        print("\n📁 Batch Prediction Example:")
        batch_result = predict_batch(input_file, output_file)
        print(batch_result.head())
