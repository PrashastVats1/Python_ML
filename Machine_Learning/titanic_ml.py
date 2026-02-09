import pandas as pd
# train_test_split is used to split the data into training and testing sets.
from sklearn.model_selection import train_test_split

# Load dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

# Drop columns not useful for ML
# These columns don’t help with predicting survival (e.g., ticket number or name), so they're removed to clean the data.
df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)

# Drop rows with missing values (Age, Embarked)
# Some rows have missing values in important columns like Age or Embarked. This line removes any row with one or more NaN values.
# A simple but effective way to clean the dataset for a beginner model.
df.dropna(inplace=True)

# Encode categorical variables: Sex, Embarked
# Sex is converted from "male"/"female" to 0/1 for machine learning use.
# Embarked (C, Q, S) is converted into dummy/one-hot columns (e.g., Embarked_Q, Embarked_S).
# drop_first=True avoids multicollinearity by dropping one category.
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Features and label
# X = input features (everything except "Survived")
# y = target label we’re trying to predict (1 = survived, 0 = died)
X = df.drop('Survived', axis=1)
y = df['Survived']

# Train/test split
# 80% of the data is used for training, 20% for testing.
# random_state=42 ensures reproducibility (same split each time).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Outputs: Total data shape after cleaning
# Train and test set shapes
print("✅ Data prepared successfully.")
print("Shape:", X.shape)
print("Train/Test Sizes:", X_train.shape, X_test.shape)
# Combine features and target into one DataFrame
df_cleaned = pd.concat([X, y], axis=1)

# Save the cleaned data to CSV
df_cleaned.to_csv("titanic_cleaned.csv", index=False)

print("✅ Cleaned dataset saved as 'titanic_cleaned.csv'")

#  Summary: What Above Code Achieves
# Cleans and preprocesses Titanic dataset
# Converts it into numeric-only features for ML
# Splits data for training/testing
# Ready for modeling with scikit-learn

# # LogisticRegression: The ML model used for binary classification (e.g., survived vs. not).
# # accuracy_score: Measures the fraction of correct predictions.
# # confusion_matrix: Tells you how well the model did in terms of true/false positives/negatives.
# # classification_report: Gives you precision, recall, F1-score, and support for each class.
# # from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# # # Step 1: Initialize model
# # # This creates a logistic regression model.
# # # max_iter=1000: Sometimes logistic regression doesn't converge with the default max_iter=100. Increasing it ensures the model has enough iterations to find the optimal weights.
# # model = LogisticRegression(max_iter=1000)  # increase max_iter to ensure convergence

# # # Step 2: Train model
# # # X_train: Feature matrix (e.g., Age, Fare, Pclass)
# # # y_train: Labels (e.g., 0 = did not survive, 1 = survived)
# # # .fit(): Trains the model by adjusting internal weights to best match X_train with y_train.
# # model.fit(X_train, y_train)

# # # Step 3: Predict on test set
# # # The model uses what it learned to predict the class labels (0 or 1) for the unseen test data (X_test).
# # # Result: y_pred is a NumPy array of predictions.
# # y_pred = model.predict(X_test)

# # # Step 4: Evaluate
# # # Compares y_pred vs. actual labels y_test and calculates the proportion of correct predictions.
# # # E.g., 0.79 means 79% of test samples were predicted correctly.
# # acc = accuracy_score(y_test, y_pred)
# # print(f"\n🔍 Accuracy: {acc:.2f}\n")

# # # This shows a matrix like:
# # # [[TN FP]
# # #  [FN TP]]
# # #TN = True Negatives (correctly predicted 0s)
# # # FP = False Positives (predicted 1 but actual was 0)
# # # FN = False Negatives (predicted 0 but actual was 1)
# # # TP = True Positives (correctly predicted 1s)
# # print("--- Confusion Matrix ---")
# # print(confusion_matrix(y_test, y_pred))

# # # This gives you detailed performance metrics:
# # # Class	Precision	Recall	F1-score	Support
# # # 0	    ...	        ... 	...	        ...
# # # 1	    ...	        ...	    ...	        ...
# # # Precision: Of all predicted class X, how many were actually class X?
# # # Recall: Of all actual class X, how many were correctly predicted?
# # # F1-score: Harmonic mean of precision and recall (good balance measure).
# # # Support: Number of actual samples for each class in y_test.
# # print("\n--- Classification Report ---")
# # print(classification_report(y_test, y_pred))

# # now train a Decision Tree, which is: Non-linear, Easy to interpret, Great for small-to-medium datasets
# # DecisionTreeClassifier from sklearn.tree is a type of supervised learning model used for classification and regression tasks.
# # It learns rules (like a flowchart) to decide the target label. It's more flexible than logistic regression because it can capture non-linear relationships.
# # from sklearn.tree import DecisionTreeClassifier

# # # Step 1: Initialize
# # # What it does: Creates a Decision Tree model with specific hyperparameters.
# # # Parameters explained: max_depth=4: Limits the depth of the tree to avoid overfitting. The tree can only split 4 levels deep.
# # # Without this, trees can keep splitting until they perfectly memorize the training set, which usually hurts generalization.
# # # random_state=42: Ensures reproducibility. You’ll get the same result each time you run the code.
# # # Why: Helps balance bias and variance — we avoid an overly complex model (high variance) by capping the tree's depth.
# # tree_model = DecisionTreeClassifier(max_depth=4, random_state=42)

# # # Step 2: Train
# # #  What it does: Trains (fits) the decision tree on the training data.
# # # How: It recursively splits the dataset based on the feature that gives the highest information gain (or lowest Gini impurity by default).
# # # Gini impurity measures how often a randomly chosen element of a set would be incorrectly labeled if it were labeled randomly and independently 
# # # according to the distribution of labels in the set. It reaches its minimum (zero) when all cases in the node fall into a single target category.
# # # Why: The model learns patterns from X_train to predict y_train. This builds the tree's structure and rules.
# # tree_model.fit(X_train, y_train)

# # # Step 3: Predict
# # # What it does: Uses the trained model to make predictions on the unseen test set.
# # # tree_preds is a NumPy array of predictions (0s or 1s) for the 143 samples in X_test.
# # # Why: This step evaluates how well the model generalizes to new data.
# # tree_preds = tree_model.predict(X_test)

# # # Step 4: Evaluate
# # # What it does: Calculates accuracy — the percentage of predictions that matched the actual values.
# # # accuracy_score compares tree_preds vs. y_test.
# # # Why: Gives a quick snapshot of model performance. But alone, it’s not enough for imbalanced data.
# # tree_acc = accuracy_score(y_test, tree_preds)

# # # What it does: Prints the accuracy with a tree emoji and formats it to 2 decimal places.
# # # Example: "🌳 Decision Tree Accuracy: 0.71" means 71% of test samples were classified correctly.
# # print(f"\n🌳 Decision Tree Accuracy: {tree_acc:.2f}\n")

# # # What it does: Prints the confusion matrix for the Decision Tree.
# # # Why: Helps you visually break down where your model is making mistakes.
# # print("--- Confusion Matrix ---")
# # print(confusion_matrix(y_test, tree_preds))

# # # What it does: Prints out detailed metrics for each class:
# # # Why: This report is critical for understanding class-wise performance, especially if your data is imbalanced (e.g., more people died than survived).
# # print("\n--- Classification Report ---")
# # print(classification_report(y_test, tree_preds))

# # import matplotlib.pyplot as plt
# # from sklearn.tree import plot_tree

# # # Set up the figure size for the tree visualization
# # # figsize controls the width and height of the visual output.
# # plt.figure(figsize=(20, 10))

# # # Plot the tree
# # # tree_model: the trained DecisionTreeClassifier
# # # filled=True: fills boxes with color to indicate class distribution
# # # feature_names: labels for each input column (used at each split node)
# # # class_names: labels for output classes (0 = not survived, 1 = survived)
# # # rounded=True: gives the boxes rounded corners for readability
# # plot_tree(
# #     tree_model,
# #     filled=True,
# #     feature_names=X.columns,
# #     class_names=["Not Survived", "Survived"],
# #     rounded=True
# # )

# # # Display the tree
# # plt.title("Decision Tree (max_depth=4)")
# # plt.show()

# # Import the RandomForestClassifier
# from sklearn.ensemble import RandomForestClassifier

# # Step 1: Initialize the Random Forest model
# # n_estimators=100: Build 100 trees in the forest
# # max_depth=5: Prevent overfitting by limiting tree depth
# # random_state=42: Ensures reproducible results
# rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

# # Step 2: Train the model
# # Trains the ensemble of decision trees using the training data
# rf_model.fit(X_train, y_train)

# # Step 3: Predict on test set
# # Predict survival on the test data
# rf_preds = rf_model.predict(X_test)

# # Step 4: Evaluate the model
# # Accuracy tells how many predictions were correct
# rf_acc = accuracy_score(y_test, rf_preds)
# print(f"\n🌲 Random Forest Accuracy: {rf_acc:.2f}\n")

# # Confusion matrix shows the true vs predicted values for each class
# print("--- Confusion Matrix ---")
# print(confusion_matrix(y_test, rf_preds))

# # Classification report gives precision, recall, and f1-score per class
# print("\n--- Classification Report ---")
# print(classification_report(y_test, rf_preds))

# # # 📊 Feature Importance Plot for Random Forest

# # import matplotlib.pyplot as plt
# # import seaborn as sns

# # # Get feature importances from the trained random forest model
# # # These tell us how important each feature was in making predictions
# # importances = rf_model.feature_importances_

# # # Match importances to feature names
# # feature_names = X.columns
# # feature_df = pd.DataFrame({
# #     'Feature': feature_names,
# #     'Importance': importances
# # })

# # # Sort the features by importance (highest first)
# # feature_df.sort_values(by='Importance', ascending=False, inplace=True)

# # # 🔽 Plotting
# # plt.figure(figsize=(10, 6))
# # sns.barplot(x='Importance', y='Feature', data=feature_df, palette='viridis')
# # plt.title('🔍 Feature Importance (Random Forest)')
# # plt.xlabel('Importance Score')
# # plt.ylabel('Feature Name')
# # plt.tight_layout()
# # plt.show()

# # cross_val_score: Splits training data into k-folds and trains/evaluates the model on each.
# from sklearn.model_selection import cross_val_score

# # We'll use the same RandomForestClassifier as before.
# from sklearn.ensemble import RandomForestClassifier

# # Step 1: Initialize model (same as before)
# rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

# # Step 2: Run 5-fold cross-validation on the full training set
# # This returns an array of 5 accuracy scores (1 per fold)
# cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)

# # Step 3: Print results
# print("🔁 Cross-Validation Accuracy Scores:", cv_scores)
# print(f"📊 Mean CV Accuracy: {cv_scores.mean():.2f}")

# # GridSearchCV: Systematically search combinations of hyperparameters
# # for the Random Forest model (like number of trees and max depth)
# # GridSearchCV: Tries every combination of parameters you define and finds the best one.
# from sklearn.model_selection import GridSearchCV

# # Step 1: Define parameter grid
# param_grid = {
#     'n_estimators': [50, 100, 200],      # Number of trees
#     'max_depth': [3, 5, 7, None],        # Tree depth (None = full depth)
# }

# # Step 2: Reuse the RandomForestClassifier, no need to set parameters now
# rf = RandomForestClassifier(random_state=42)

# # Step 3: Initialize GridSearchCV
# # cv=5: Use 5-fold cross-validation
# # n_jobs=-1: Use all CPU cores to speed up search
# grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1)

# # Step 4: Fit grid search on training data
# grid_search.fit(X_train, y_train)

# # Step 5: Print best parameters + score
# print("✅ Best Parameters:", grid_search.best_params_)
# print(f"🏆 Best CV Score: {grid_search.best_score_:.2f}")

# # Use the best estimator to predict on test set
# best_rf = grid_search.best_estimator_
# y_pred = best_rf.predict(X_test)

# # Evaluate
# from sklearn.metrics import accuracy_score, classification_report
# print(f"🔍 Final Test Accuracy: {accuracy_score(y_test, y_pred):.2f}")
# print(classification_report(y_test, y_pred))

import joblib

# # Save the trained best model to a file named 'random_forest_model.pkl'
# joblib.dump(best_rf, 'random_forest_model.pkl')

# print("✅ Model saved successfully as 'random_forest_model.pkl'")

# # Load the Model Later (Anywhere, Anytime)
# # You can reuse it later like this:

# Load the model from file
loaded_model = joblib.load('random_forest_model.pkl')

# Use it to predict
predictions = loaded_model.predict(X_test)

print(predictions[:5])  # show first 5 predictions