# Import required libraries
import os  # For creating directories
import pandas as pd  # For data manipulation
import matplotlib.pyplot as plt  # For plotting
import seaborn as sns  # Optional: for more aesthetic plots

# Import scikit-learn tools for ML models and evaluation
from sklearn.model_selection import train_test_split  # To split dataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score  # Evaluation metrics
from sklearn.linear_model import LogisticRegression  # Model 1: Logistic Regression
from sklearn.tree import DecisionTreeClassifier  # Model 2: Decision Tree
from sklearn.ensemble import RandomForestClassifier  # Model 3: Random Forest
from sklearn.neighbors import KNeighborsClassifier  # Model 4: K-Nearest Neighbors
from sklearn.svm import SVC  # Model 5: Support Vector Classifier
from joblib import load  # (Not used here, but useful to load saved models later)

# Create a directory named 'plots' if it doesn't already exist
os.makedirs("plots", exist_ok=True)

# Load the cleaned Titanic dataset
csv_path = "data/titanic_cleaned.csv"  # Path to your cleaned CSV file
df = pd.read_csv(csv_path)  # Load the data into a DataFrame
print("Loaded columns:", df.columns.tolist())  # Print loaded column names

# Drop columns that are not useful for modeling
df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# Define which columns should be numeric and convert them from string to float/int
numeric_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare", "Survived"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")  # Convert to numeric, invalid entries become NaN

# Drop rows that still contain missing values in important numeric columns
df = df.dropna(subset=numeric_cols)

# Ensure the target column 'Survived' is treated as an integer (0 or 1)
df["Survived"] = df["Survived"].astype(int)

# Convert categorical variables into dummy/indicator variables using one-hot encoding
# drop_first=True avoids multicollinearity by removing one column from each category
df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

# Print data types of all columns after cleaning and encoding
print("\nData types after cleaning:\n", df.dtypes)

# Split the data into features (X) and target label (y)
X = df.drop("Survived", axis=1)  # All columns except target
y = df["Survived"]  # The target column

# Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define a dictionary of models to compare
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),  # Added max_iter to ensure convergence
    "DecisionTree": DecisionTreeClassifier(max_depth=5),  # Limit depth to avoid overfitting
    "RandomForest": RandomForestClassifier(max_depth=5),  # Same for Random Forest
    "KNN": KNeighborsClassifier(n_neighbors=5),  # K-Nearest Neighbors with k=5
    "SVM": SVC(kernel='linear', probability=True)  # Linear Support Vector Machine
}

# Create a list to store performance results
results = []

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)  # Train the model on the training data
    y_pred = model.predict(X_test)  # Predict labels on the test set

    # Append the evaluation metrics to the results list
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),  # Overall correctness
        "Precision": precision_score(y_test, y_pred),  # TP / (TP + FP)
        "Recall": recall_score(y_test, y_pred),  # TP / (TP + FN)
        "F1 Score": f1_score(y_test, y_pred)  # Harmonic mean of precision and recall
    })

# Convert the results list into a DataFrame for easier visualization
results_df = pd.DataFrame(results)
print("\nModel Comparison Table:\n", results_df)  # Print results table to console

# Plotting the comparison as a bar chart
plt.figure(figsize=(12, 6))  # Set figure size
results_df.set_index("Model").plot(kind="bar", figsize=(12, 6))  # Bar chart using model names as index
plt.title("Model Performance Comparison")  # Chart title
plt.ylabel("Score")  # Y-axis label
plt.xticks(rotation=0)  # Keep model names horizontal
plt.tight_layout()  # Prevent label clipping
plt.savefig("plots/model_comparison.png")  # Save the plot as an image
plt.show()  # Display the plot
