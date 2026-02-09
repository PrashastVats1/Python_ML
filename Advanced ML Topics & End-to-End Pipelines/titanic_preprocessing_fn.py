import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_titanic_data(df: pd.DataFrame, scale: bool = True):
    """
    Preprocess the raw Titanic dataset manually for models that do not handle categorical features.

    Parameters:
    - df (pd.DataFrame): Raw Titanic DataFrame
    - scale (bool): Whether to apply StandardScaler to numerical features

    Returns:
    - pd.DataFrame: Preprocessed DataFrame (numerical + encoded features)
    """
    df = df.copy()

    # --- 1. Drop irrelevant columns ---
    drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True, errors='ignore')

    # --- 2. Handle missing values ---
    df['Age'] = df['Age'].fillna(df['Age'].median())           # Fill Age with median
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])  # Fill Embarked with most common value

    # --- 3. Encode categorical variables ---
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})         # Binary encoding
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})  # Ordinal encoding

    # --- 4. Optional: Scale numerical features ---
    if scale:
        numeric_cols = ['Age', 'Fare', 'SibSp', 'Parch']
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df

#Usage Example:
# # Load raw cleaned Titanic CSV (with strings in 'Sex', 'Embarked', etc.)
# df_raw = pd.read_csv("data/titanic_cleaned.csv")

# # Separate features and target
# X = df_raw.drop("Survived", axis=1)
# y = df_raw["Survived"].astype(int)

# # Preprocess for manual model training (e.g., SVM)
# X_processed = preprocess_titanic_data(X)

# # Split for training/testing
# from sklearn.model_selection import train_test_split
# X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
