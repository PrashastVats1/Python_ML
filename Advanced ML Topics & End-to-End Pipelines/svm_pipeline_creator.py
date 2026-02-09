# SVM Pipeline Creator and Saver
# This script creates a complete SVM pipeline with preprocessing and saves it as a .pkl file

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump
import os

# Create models directory if it doesn't exist
os.makedirs("models", exist_ok=True)

print("🚀 Creating SVM Pipeline for Titanic Dataset")
print("=" * 60)

# Load the data
print("📊 Loading and preparing data...")
df = pd.read_csv("data/titanic_cleaned.csv")
print(f"Original data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Drop irrelevant columns
df_clean = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors='ignore')

# Convert numeric columns (handle string numbers)
numeric_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
for col in numeric_cols:
    if col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

# Convert target variable
df_clean["Survived"] = pd.to_numeric(df_clean["Survived"], errors="coerce")

print(f"Data shape after cleaning: {df_clean.shape}")
print(f"Missing values:\n{df_clean.isnull().sum()}")

# Separate features and target
X = df_clean.drop("Survived", axis=1)
y = df_clean["Survived"]

# Remove rows where target is missing
mask = ~y.isnull()
X = X[mask]
y = y[mask].astype(int)

print(f"Final data shape: X={X.shape}, y={y.shape}")
print(f"Target distribution:\n{y.value_counts()}")

# Define column types for preprocessing
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

# Filter features that actually exist in the dataset
numeric_features = [col for col in numeric_features if col in X.columns]
categorical_features = [col for col in categorical_features if col in X.columns]

print(f"Numeric features: {numeric_features}")
print(f"Categorical features: {categorical_features}")

# Create preprocessing pipelines for numeric and categorical data
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),  # Fill missing values with median
    ('scaler', StandardScaler())                    # Standardize features
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),  # Fill missing with most frequent
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))  # One-hot encode
])

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# Create the complete SVM pipeline
svm_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', SVC(
        kernel='rbf',           # Radial basis function kernel
        probability=True,       # Enable probability predictions
        random_state=42,
        C=1.0,                 # Regularization parameter
        gamma='scale'          # Kernel coefficient
    ))
])

print("\n🔧 SVM Pipeline Structure:")
print("=" * 40)
for i, (name, step) in enumerate(svm_pipeline.steps):
    print(f"Step {i+1}: {name}")
    print(f"   Type: {type(step).__name__}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Data split:")
print(f"Training set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Train the pipeline
print("\n🎯 Training SVM Pipeline...")
svm_pipeline.fit(X_train, y_train)

# Make predictions
y_pred = svm_pipeline.predict(X_test)
y_pred_proba = svm_pipeline.predict_proba(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📈 Model Performance:")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

# Save the pipeline
pipeline_path = "model/svm_titanic_pipeline.pkl"
dump(svm_pipeline, pipeline_path)
print(f"\n💾 Pipeline saved to: {pipeline_path}")

# Test loading the saved pipeline
print("\n🔍 Testing saved pipeline...")
from joblib import load
loaded_pipeline = load(pipeline_path)

# Test with same data
test_pred = loaded_pipeline.predict(X_test[:5])
test_proba = loaded_pipeline.predict_proba(X_test[:5])

print("✅ Pipeline loaded and tested successfully!")
print(f"Sample predictions: {test_pred}")
print(f"Sample probabilities:\n{test_proba}")

# Optional: Hyperparameter tuning (uncomment if you want to optimize)
print("\n🔧 Optional: Hyperparameter Tuning")
print("=" * 40)
print("Would you like to perform hyperparameter tuning? (This may take a few minutes)")
print("Uncomment the section below if yes...")

"""
# Hyperparameter tuning (uncomment to use)
param_grid = {
    'classifier__C': [0.1, 1, 10, 100],
    'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
    'classifier__kernel': ['rbf', 'linear', 'poly']
}

print("🔍 Performing Grid Search for hyperparameter tuning...")
grid_search = GridSearchCV(
    svm_pipeline, 
    param_grid, 
    cv=5, 
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Save the best model
best_pipeline = grid_search.best_estimator_
dump(best_pipeline, "models/svm_titanic_pipeline_optimized.pkl")
print("💾 Optimized pipeline saved to: models/svm_titanic_pipeline_optimized.pkl")
"""

# Create a simple usage example
print("\n📝 Usage Example:")
print("=" * 40)
print("""
# To use the saved SVM pipeline:

from joblib import load
import pandas as pd

# Load the pipeline
svm_pipeline = load("models/svm_titanic_pipeline.pkl")

# Load and prepare new data (same format as training)
new_data = pd.DataFrame({
    'Pclass': [3, 1, 2],
    'Sex': ['male', 'female', 'male'], 
    'Age': [22, 35, 28],
    'SibSp': [1, 0, 1],
    'Parch': [0, 1, 0],
    'Fare': [7.25, 53.1, 13.0],
    'Embarked': ['S', 'C', 'Q']
})

# Make predictions
predictions = svm_pipeline.predict(new_data)
probabilities = svm_pipeline.predict_proba(new_data)

print("Predictions:", predictions)
print("Probabilities:", probabilities)
""")

print("\n✅ SVM Pipeline creation completed!")
print(f"📁 Pipeline saved in: {os.path.abspath(pipeline_path)}")