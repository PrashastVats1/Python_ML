import joblib
import pandas as pd
import numpy as np
import json
from typing import List, Union

# -------------------------------
# Load the saved pipeline
# -------------------------------
pipeline = joblib.load("titanic_pipeline.pkl")

# -------------------------------
# Define required columns
# -------------------------------
REQUIRED_COLUMNS = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

# -------------------------------
# Input validation
# -------------------------------
def validate_input(data: Union[dict, List[dict]]) -> pd.DataFrame:
    """
    Validates and converts input data into a DataFrame.
    Raises ValueError if validation fails.
    """
    if isinstance(data, dict):
        data = [data]  # convert to list of one

    df = pd.DataFrame(data)

    # Check for missing columns
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Type conversions
    try:
        df['Pclass'] = df['Pclass'].astype(int)
        df['Sex'] = df['Sex'].astype(str)
        df['Age'] = df['Age'].astype(float)
        df['SibSp'] = df['SibSp'].astype(int)
        df['Parch'] = df['Parch'].astype(int)
        df['Fare'] = df['Fare'].astype(float)
        df['Embarked'] = df['Embarked'].astype(str)
    except Exception as e:
        raise ValueError(f"Data type error: {e}")

    return df

# -------------------------------
# Prediction Function
# -------------------------------
def predict_survival(input_data):
    try:
        df = validate_input(input_data)
        predictions = pipeline.predict(df)
        probabilities = pipeline.predict_proba(df)[:, 1]  # Probability of survival
        df_result = df.copy()
        df_result['Predicted_Survival'] = predictions
        df_result['Survival_Probability'] = probabilities.round(3)
        return df_result
    except Exception as e:
        return {"error": str(e)}

# -------------------------------
# Example usage
# -------------------------------
if __name__ == "__main__":
    # Example: Batch input with 2 passengers
    example_data = [
        {
            "Pclass": 3,
            "Sex": "male",
            "Age": 22.0,
            "SibSp": 1,
            "Parch": 0,
            "Fare": 7.25,
            "Embarked": "S"
        },
        {
            "Pclass": 1,
            "Sex": "female",
            "Age": 38.0,
            "SibSp": 1,
            "Parch": 0,
            "Fare": 71.2833,
            "Embarked": "C"
        }
    ]

    results = predict_survival(example_data)

    if isinstance(results, pd.DataFrame):
        print(results.to_string(index=False))
    else:
        print("❌ Error:", results['error'])
