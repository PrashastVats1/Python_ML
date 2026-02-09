# new file: clean end-to-end pipeline

# Import necessary modules
from sklearn.pipeline import Pipeline                           # To chain preprocessing + model
from sklearn.compose import ColumnTransformer                   # To apply transformers to specific column types
from sklearn.ensemble import RandomForestClassifier             # Our final model
from sklearn.preprocessing import OneHotEncoder, StandardScaler # Preprocessing tools
from sklearn.model_selection import train_test_split            # To split data into training/testing sets
from sklearn.metrics import classification_report, accuracy_score # Evaluation metrics
import joblib                                                   # To save/load the full pipeline
import pandas as pd                                             # To load and manipulate the dataset

# Step 1: Load the final cleaned Titanic dataset
df = pd.read_csv('titanic_cleaned.csv')  # Replace with actual cleaned file name if needed

# Step 2: Separate features (X) and target variable (y)
# Drop irrelevant or high-missing-value columns
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# Drop rows with missing values in relevant columns
df = df.dropna(subset=["Age", "Embarked", "Fare"])

# Separate features and target
X = df.drop("Survived", axis=1)
y = df["Survived"]


# Step 3: Split into training and test datasets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Identify numerical and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()  # e.g. Age, Fare
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()            # e.g. Sex, Embarked

# Step 5: Define transformations for each type of column
num_transformer = StandardScaler()                           # Normalize numerical features
cat_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)  # One-hot encode categories

# Step 6: Combine the transformations using a ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_cols),  # Apply scaler to numerical columns
        ("cat", cat_transformer, cat_cols)   # Apply encoder to categorical columns
    ]
)

# Step 7: Create a full pipeline with preprocessing + model
pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),  # First apply preprocessing steps
    ("classifier", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42))  # Then train model
])

# Step 8: Fit the pipeline using training data
pipeline.fit(X_train, y_train)

# Step 9: Make predictions and evaluate performance
y_pred = pipeline.predict(X_test)                           # Predict using test features
print("\n📊 Classification Report:")                        
print(classification_report(y_test, y_pred))                # Show precision, recall, F1-score
print(f"✅ Final Test Accuracy: {accuracy_score(y_test, y_pred):.2f}")  # Show accuracy score

# Step 10: Save the entire trained pipeline to a file
joblib.dump(pipeline, "titanic_pipeline.pkl")               # Saves everything: preprocessing + model
print("💾 Pipeline saved as 'titanic_pipeline.pkl'")
