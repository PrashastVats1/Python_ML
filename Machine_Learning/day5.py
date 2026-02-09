# import pandas as pd
# # train_test_split is used to split the data into training and testing sets.
# from sklearn.model_selection import train_test_split

# # Load dataset
# url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
# df = pd.read_csv(url)

# # Drop columns not useful for ML
# # These columns don’t help with predicting survival (e.g., ticket number or name), so they're removed to clean the data.
# df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)

# # Drop rows with missing values (Age, Embarked)
# # Some rows have missing values in important columns like Age or Embarked. This line removes any row with one or more NaN values.
# # A simple but effective way to clean the dataset for a beginner model.
# df.dropna(inplace=True)

# # Encode categorical variables: Sex, Embarked
# # Sex is converted from "male"/"female" to 0/1 for machine learning use.
# # Embarked (C, Q, S) is converted into dummy/one-hot columns (e.g., Embarked_Q, Embarked_S).
# # drop_first=True avoids multicollinearity by dropping one category.
# df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
# df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# # Features and label
# # X = input features (everything except "Survived")
# # y = target label we’re trying to predict (1 = survived, 0 = died)
# X = df.drop('Survived', axis=1)
# y = df['Survived']

# # Train/test split
# # 80% of the data is used for training, 20% for testing.
# # random_state=42 ensures reproducibility (same split each time).
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42)

# # Outputs: Total data shape after cleaning
# # Train and test set shapes
# print("✅ Data prepared successfully.")
# print("Shape:", X.shape)
# print("Train/Test Sizes:", X_train.shape, X_test.shape)

# #  Summary: What Above Code Achieves
# # Cleans and preprocesses Titanic dataset
# # Converts it into numeric-only features for ML
# # Splits data for training/testing
# # Ready for modeling with scikit-learn

# # LogisticRegression: The ML model used for binary classification (e.g., survived vs. not).
# # accuracy_score: Measures the fraction of correct predictions.
# # confusion_matrix: Tells you how well the model did in terms of true/false positives/negatives.
# # classification_report: Gives you precision, recall, F1-score, and support for each class.
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # Step 1: Initialize model
# # This creates a logistic regression model.
# # max_iter=1000: Sometimes logistic regression doesn't converge with the default max_iter=100. Increasing it ensures the model has enough iterations to find the optimal weights.
# model = LogisticRegression(max_iter=1000)  # increase max_iter to ensure convergence

# # Step 2: Train model
# # X_train: Feature matrix (e.g., Age, Fare, Pclass)
# # y_train: Labels (e.g., 0 = did not survive, 1 = survived)
# # .fit(): Trains the model by adjusting internal weights to best match X_train with y_train.
# model.fit(X_train, y_train)

# # Step 3: Predict on test set
# # The model uses what it learned to predict the class labels (0 or 1) for the unseen test data (X_test).
# # Result: y_pred is a NumPy array of predictions.
# y_pred = model.predict(X_test)

# # Step 4: Evaluate
# # Compares y_pred vs. actual labels y_test and calculates the proportion of correct predictions.
# # E.g., 0.79 means 79% of test samples were predicted correctly.
# acc = accuracy_score(y_test, y_pred)
# print(f"\n🔍 Accuracy: {acc:.2f}\n")

# # This shows a matrix like:
# # [[TN FP]
# #  [FN TP]]
# #TN = True Negatives (correctly predicted 0s)
# # FP = False Positives (predicted 1 but actual was 0)
# # FN = False Negatives (predicted 0 but actual was 1)
# # TP = True Positives (correctly predicted 1s)
# print("--- Confusion Matrix ---")
# print(confusion_matrix(y_test, y_pred))

# # This gives you detailed performance metrics:
# # Class	Precision	Recall	F1-score	Support
# # 0	    ...	        ... 	...	        ...
# # 1	    ...	        ...	    ...	        ...
# # Precision: Of all predicted class X, how many were actually class X?
# # Recall: Of all actual class X, how many were correctly predicted?
# # F1-score: Harmonic mean of precision and recall (good balance measure).
# # Support: Number of actual samples for each class in y_test.
# print("\n--- Classification Report ---")
# print(classification_report(y_test, y_pred))

# # now train a Decision Tree, which is: Non-linear, Easy to interpret, Great for small-to-medium datasets
# # DecisionTreeClassifier from sklearn.tree is a type of supervised learning model used for classification and regression tasks.
# # It learns rules (like a flowchart) to decide the target label. It's more flexible than logistic regression because it can capture non-linear relationships.
# from sklearn.tree import DecisionTreeClassifier

# # Step 1: Initialize
# # What it does: Creates a Decision Tree model with specific hyperparameters.
# # Parameters explained: max_depth=4: Limits the depth of the tree to avoid overfitting. The tree can only split 4 levels deep.
# # Without this, trees can keep splitting until they perfectly memorize the training set, which usually hurts generalization.
# # random_state=42: Ensures reproducibility. You’ll get the same result each time you run the code.
# # Why: Helps balance bias and variance — we avoid an overly complex model (high variance) by capping the tree's depth.
# tree_model = DecisionTreeClassifier(random_state=42)

# # Step 2: Train
# #  What it does: Trains (fits) the decision tree on the training data.
# # How: It recursively splits the dataset based on the feature that gives the highest information gain (or lowest Gini impurity by default).
# # Gini impurity measures how often a randomly chosen element of a set would be incorrectly labeled if it were labeled randomly and independently 
# # according to the distribution of labels in the set. It reaches its minimum (zero) when all cases in the node fall into a single target category.
# # Gini impurity measures how often a randomly chosen element of a set would be incorrectly labeled if it were labeled randomly and 
# # independently according to the distribution of labels in the set. It reaches its minimum (zero) when all cases in the node fall into a single target category.
# # Why: The model learns patterns from X_train to predict y_train. This builds the tree's structure and rules.
# tree_model.fit(X_train, y_train)

# # Step 3: Predict
# # What it does: Uses the trained model to make predictions on the unseen test set.
# # tree_preds is a NumPy array of predictions (0s or 1s) for the 143 samples in X_test.
# # Why: This step evaluates how well the model generalizes to new data.
# tree_preds = tree_model.predict(X_test)

# # Step 4: Evaluate
# # What it does: Calculates accuracy — the percentage of predictions that matched the actual values.
# # accuracy_score compares tree_preds vs. y_test.
# # Why: Gives a quick snapshot of model performance. But alone, it’s not enough for imbalanced data.
# tree_acc = accuracy_score(y_test, tree_preds)

# # What it does: Prints the accuracy with a tree emoji and formats it to 2 decimal places.
# # Example: "🌳 Decision Tree Accuracy: 0.71" means 71% of test samples were classified correctly.
# print(f"\n🌳 Decision Tree Accuracy: {tree_acc:.2f}\n")

# # What it does: Prints the confusion matrix for the Decision Tree.
# # Why: Helps you visually break down where your model is making mistakes.
# print("--- Confusion Matrix ---")
# print(confusion_matrix(y_test, tree_preds))

# # What it does: Prints out detailed metrics for each class:
# # Why: This report is critical for understanding class-wise performance, especially if your data is imbalanced (e.g., more people died than survived).
# print("\n--- Classification Report ---")
# print(classification_report(y_test, tree_preds))

# import matplotlib.pyplot as plt
# from sklearn.tree import plot_tree

# # plt.figure(figsize=(20, 10))  # Make the plot big enough to read
# # plot_tree(tree_model, feature_names=X.columns, class_names=["Not Survived", "Survived"], filled=True)
# # plt.title("Full Decision Tree (no depth limit)")
# # plt.show()

# # Predict on training set
# train_preds = tree_model.predict(X_train)
# train_acc = accuracy_score(y_train, train_preds)
# print(f"\n📊 Training Accuracy: {train_acc:.2f}")
# print(f"📉 Test Accuracy    : {tree_acc:.2f}")

# from sklearn.model_selection import GridSearchCV

# # Define range of depths to try
# param_grid = {'max_depth': range(1, 11)}  # Try depths from 1 to 10

# # GridSearchCV: tries all depths and uses cross-validation
# grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
# grid_search.fit(X_train, y_train)

# # Show best depth and accuracy
# print(f"\n🔍 Best max_depth: {grid_search.best_params_['max_depth']}")
# print(f"🏆 Best CV Score : {grid_search.best_score_:.2f}")

# # Re-train best model on full training set and evaluate
# best_tree = grid_search.best_estimator_
# best_preds = best_tree.predict(X_test)
# print(f"\n🌟 Best Tree Test Accuracy: {accuracy_score(y_test, best_preds):.2f}")
# print("--- Confusion Matrix ---")
# print(confusion_matrix(y_test, best_preds))
# print("\n--- Classification Report ---")
# print(classification_report(y_test, best_preds))

# from sklearn.ensemble import RandomForestClassifier

# rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
# rf_model.fit(X_train, y_train)
# rf_preds = rf_model.predict(X_test)

# rf_acc = accuracy_score(y_test, rf_preds)
# print(f"\n🌲 Random Forest Accuracy: {rf_acc:.2f}")
# print("--- Confusion Matrix ---")
# print(confusion_matrix(y_test, rf_preds))
# print("\n--- Classification Report ---")
# print(classification_report(y_test, rf_preds))

# plt.figure(figsize=(20, 10))  # Make the plot big enough to read
# plot_tree(best_tree, feature_names=X.columns, class_names=["Not Survived", "Survived"], filled=True)
# plt.title("Random Forest(100)")
# plt.show()

import joblib
import pandas as pd

# Load saved pipeline
pipeline = joblib.load("titanic_pipeline.pkl")

# Load or define new data (must match training features!)
new_data = pd.DataFrame([
    {
        "Pclass": 3,
        "Sex": "male",
        "Age": 22.0,
        "SibSp": 1,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S"
    }
])

# Predict using the pipeline (automatically preprocesses + classifies)
preds = pipeline.predict(new_data)

print(preds)  # Output: [0] or [1] — predicted survival
