# # %% [markdown]
# # 📌 Evaluation Metrics Demo with Titanic Dataset

# # %% 
# import pandas as pd                     # For data manipulation
# from joblib import load                 # To load the saved model pipeline
# from sklearn.metrics import (           # Metrics for classification evaluation
#     accuracy_score, precision_score, recall_score,
#     f1_score, confusion_matrix, ConfusionMatrixDisplay,
#     roc_curve, auc, classification_report
# )
# import matplotlib.pyplot as plt
# from sklearn.svm import SVC
# from sklearn.model_selection import train_test_split  # To split data into training and testing
# import os

# # Create directories if they don't exist
# os.makedirs("plots", exist_ok=True)

# # Load Titanic data (already cleaned and preprocessed)
# df = pd.read_csv("data/titanic_cleaned.csv")          # Read the cleaned CSV file into a DataFrame
# print("Original columns:", df.columns.tolist())       # Print column names to confirm structure
# # Add this right after loading your CSV to diagnose the issue
# print("Data types:")
# print(df.dtypes)
# print("\nSample Age values:")
# print(df['Age'].head(10))
# print("\nUnique Age values (first 20):")
# print(df['Age'].unique()[:20])

# # ============================================================================
# # SOLUTION: Keep the data in the same format as when the pipeline was trained
# # ============================================================================

# # Only drop columns that are definitely not needed for modeling
# # Keep 'Sex' and 'Embarked' as categorical - let the pipeline handle encoding
# df_clean = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# # Convert data types FIRST before handling missing values
# print("Converting data types...")
# df_clean["Survived"] = pd.to_numeric(df_clean["Survived"], errors="coerce")
# df_clean["Pclass"] = pd.to_numeric(df_clean["Pclass"], errors="coerce")
# df_clean["Age"] = pd.to_numeric(df_clean["Age"], errors="coerce")
# df_clean["SibSp"] = pd.to_numeric(df_clean["SibSp"], errors="coerce")
# df_clean["Parch"] = pd.to_numeric(df_clean["Parch"], errors="coerce")
# df_clean["Fare"] = pd.to_numeric(df_clean["Fare"], errors="coerce")

# print("Data types after conversion:")
# print(df_clean.dtypes)

# # NOW handle missing values after proper data type conversion
# print("Handling missing values...")
# print(f"Missing values before handling:\n{df_clean.isnull().sum()}")

# # Handle missing values for Age and Embarked (common in Titanic dataset)
# df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
# df_clean['Embarked'] = df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0])
# df_clean['Fare'] = df_clean['Fare'].fillna(df_clean['Fare'].median())

# print(f"Missing values after handling:\n{df_clean.isnull().sum()}")

# # Drop any remaining rows with missing values
# df_clean = df_clean.dropna()

# print("Cleaned columns:", df_clean.columns.tolist())
# print("Data shape:", df_clean.shape)
# print("Data types:\n", df_clean.dtypes)

# # Split X and y after cleaning
# X = df_clean.drop("Survived", axis=1)                 # Features (keep original format)
# y = df_clean["Survived"]                              # Target

# # Split the dataset into train and test sets
# X_train, X_test, y_train, y_test = train_test_split(  
#     X, y, test_size=0.2, random_state=42              # 80% train, 20% test; reproducible split
# )

# y_test = y_test.astype(int)  # Convert to integers for evaluation metrics

# print("\nX_test columns:", X_test.columns.tolist())
# print("X_test shape:", X_test.shape)

# # Load the trained pipeline which includes preprocessing + model
# try:
#     pipeline = load("model/titanic_pipeline.pkl")     # Load serialized pipeline with joblib
#     print("Pipeline loaded successfully!")
    
#     # Check what the pipeline expects
#     if hasattr(pipeline, 'feature_names_in_'):
#         print("Pipeline expects features:", pipeline.feature_names_in_)
    
# except FileNotFoundError:
#     print("Error: Pipeline file not found. Please ensure 'model/titanic_pipeline.pkl' exists.")
#     exit()

# # Use the pipeline to predict on the test set
# try:
#     y_pred = pipeline.predict(X_test)                 # Get predicted class labels
#     print("Predictions generated successfully!")
    
#     # 🔍 Print classification evaluation metrics
#     print("\n" + "="*50)
#     print("📊 PIPELINE MODEL EVALUATION METRICS")
#     print("="*50)
#     print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
#     print(f"Precision: {precision_score(y_test, y_pred):.4f}")
#     print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
#     print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")

#     # --- Confusion Matrix Plot ---
#     cm = confusion_matrix(y_test, y_pred)
    
#     # Get class labels from the pipeline or use default
#     if hasattr(pipeline, 'classes_'):
#         class_labels = pipeline.classes_
#     else:
#         class_labels = ['Not Survived', 'Survived']
    
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
#     disp.plot(cmap="Blues", values_format="d")
#     plt.title("Confusion Matrix - Pipeline Model")
#     plt.tight_layout()
#     plt.savefig("plots/confusion_matrix.png", dpi=300, bbox_inches='tight')
#     plt.close()

#     # --- ROC Curve Plot ---
#     # Check if pipeline supports probability prediction
#     if hasattr(pipeline, 'predict_proba'):
#         y_probs = pipeline.predict_proba(X_test)[:, 1]  # Probabilities for positive class
        
#         fpr, tpr, thresholds = roc_curve(y_test, y_probs)
#         roc_auc = auc(fpr, tpr)
        
#         plt.figure(figsize=(8, 6))
#         plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f})", color="darkorange", linewidth=2)
#         plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
#         plt.xlabel("False Positive Rate")
#         plt.ylabel("True Positive Rate")
#         plt.title("ROC Curve - Pipeline Model")
#         plt.legend()
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
#         plt.savefig("plots/roc_curve.png", dpi=300, bbox_inches='tight')
#         plt.close()
#     else:
#         print("Warning: Pipeline doesn't support probability prediction. Skipping ROC curve.")

#     # --- Classification Report ---
#     print("\n📋 DETAILED CLASSIFICATION REPORT:")
#     print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

# except Exception as e:
#     print(f"Error during prediction: {e}")
#     print("This might be due to feature mismatch between training and test data.")

# # %% [markdown]
# # 📌 Evaluation Metrics for SVM Model (Trained Separately)

# print("\n" + "="*50)
# print("📊 SVM MODEL EVALUATION METRICS")
# print("="*50)

# # Process data for SVM (manual preprocessing)
# df_svm = pd.read_csv("data/titanic_cleaned.csv")
# df_svm = df_svm.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")

# # Convert data types FIRST for SVM data
# print("Converting SVM data types...")
# df_svm["Survived"] = pd.to_numeric(df_svm["Survived"], errors="coerce")
# df_svm["Pclass"] = pd.to_numeric(df_svm["Pclass"], errors="coerce")
# df_svm["Age"] = pd.to_numeric(df_svm["Age"], errors="coerce")
# df_svm["SibSp"] = pd.to_numeric(df_svm["SibSp"], errors="coerce")
# df_svm["Parch"] = pd.to_numeric(df_svm["Parch"], errors="coerce")
# df_svm["Fare"] = pd.to_numeric(df_svm["Fare"], errors="coerce")

# # Handle missing values AFTER data type conversion
# df_clean['Age'] = df_clean['Age'].fillna(df_clean['Age'].median())
# df_clean['Embarked'] = df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0])
# df_clean['Fare'] = df_clean['Fare'].fillna(df_clean['Fare'].median())

# # Convert categorical columns to dummy variables for SVM
# df_svm = pd.get_dummies(df_svm, columns=["Sex", "Embarked"], drop_first=True)
# df_svm = df_svm.dropna()

# X_svm = df_svm.drop("Survived", axis=1)
# y_svm = df_svm["Survived"].astype(int)

# X_train_svm, X_test_svm, y_train_svm, y_test_svm = train_test_split(
#     X_svm, y_svm, test_size=0.2, random_state=42
# )

# print(f"SVM training data shape: {X_train_svm.shape}")
# print(f"SVM test data shape: {X_test_svm.shape}")

# # Train SVM
# svm_model = SVC(probability=True, random_state=42, kernel='rbf', C=1.0)
# svm_model.fit(X_train_svm, y_train_svm)

# # Predict with SVM
# y_pred_svm = svm_model.predict(X_test_svm)
# y_probs_svm = svm_model.predict_proba(X_test_svm)[:, 1]

# # SVM Evaluation Metrics
# print(f"Accuracy:  {accuracy_score(y_test_svm, y_pred_svm):.4f}")
# print(f"Precision: {precision_score(y_test_svm, y_pred_svm):.4f}")
# print(f"Recall:    {recall_score(y_test_svm, y_pred_svm):.4f}")
# print(f"F1 Score:  {f1_score(y_test_svm, y_pred_svm):.4f}")

# # SVM Confusion Matrix
# cm_svm = confusion_matrix(y_test_svm, y_pred_svm)
# disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=['Not Survived', 'Survived'])
# disp_svm.plot(cmap="Purples", values_format="d")
# plt.title("Confusion Matrix - SVM Model")
# plt.tight_layout()
# plt.savefig("plots/confusion_matrix_svm.png", dpi=300, bbox_inches='tight')
# plt.close()

# # SVM ROC Curve
# fpr_svm, tpr_svm, _ = roc_curve(y_test_svm, y_probs_svm)
# roc_auc_svm = auc(fpr_svm, tpr_svm)

# plt.figure(figsize=(8, 6))
# plt.plot(fpr_svm, tpr_svm, label=f"SVM ROC (AUC = {roc_auc_svm:.3f})", color="green", linewidth=2)
# plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
# plt.xlabel("False Positive Rate")
# plt.ylabel("True Positive Rate")
# plt.title("ROC Curve - SVM Model")
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig("plots/roc_curve_svm.png", dpi=300, bbox_inches='tight')
# plt.close()

# # SVM Classification Report
# print("\n📋 SVM DETAILED CLASSIFICATION REPORT:")
# print(classification_report(y_test_svm, y_pred_svm, target_names=['Not Survived', 'Survived']))

# print("\n✅ Evaluation completed! Check the 'plots' directory for visualization files.")

# %% [markdown]
# 📌 Evaluation Metrics Demo with Titanic Dataset - Using Saved Pipelines

# %% 
import pandas as pd                     # For data manipulation
from joblib import load                 # To load the saved model pipeline
from sklearn.metrics import (           # Metrics for classification evaluation
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, classification_report
)
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split  # To split data into training and testing
import os

# Create directories if they don't exist
os.makedirs("plots", exist_ok=True)

# Load Titanic data (already cleaned and preprocessed)
df = pd.read_csv("data/titanic_cleaned.csv")          # Read the cleaned CSV file into a DataFrame
print("Original columns:", df.columns.tolist())       # Print column names to confirm structure

# ============================================================================
# DATA PREPARATION (Same format for both pipelines)
# ============================================================================

# Only drop columns that are definitely not needed for modeling
# Keep 'Sex' and 'Embarked' as categorical - let the pipeline handle encoding
df_clean = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])

# Convert data types FIRST before handling missing values
print("Converting data types...")
df_clean["Survived"] = pd.to_numeric(df_clean["Survived"], errors="coerce")
df_clean["Pclass"] = pd.to_numeric(df_clean["Pclass"], errors="coerce")
df_clean["Age"] = pd.to_numeric(df_clean["Age"], errors="coerce")
df_clean["SibSp"] = pd.to_numeric(df_clean["SibSp"], errors="coerce")
df_clean["Parch"] = pd.to_numeric(df_clean["Parch"], errors="coerce")
df_clean["Fare"] = pd.to_numeric(df_clean["Fare"], errors="coerce")

print("Data types after conversion:")
print(df_clean.dtypes)

# NOW handle missing values after proper data type conversion
print("Handling missing values...")
print(f"Missing values before handling:\n{df_clean.isnull().sum()}")

# Handle missing values for Age and Embarked (common in Titanic dataset)
df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)
df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0], inplace=True)
df_clean['Fare'].fillna(df_clean['Fare'].median(), inplace=True)

print(f"Missing values after handling:\n{df_clean.isnull().sum()}")

# Drop any remaining rows with missing values
df_clean = df_clean.dropna()

print("Cleaned columns:", df_clean.columns.tolist())
print("Data shape:", df_clean.shape)

# Split X and y after cleaning
X = df_clean.drop("Survived", axis=1)                 # Features (keep original format)
y = df_clean["Survived"]                              # Target

# Split the dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(  
    X, y, test_size=0.2, random_state=42              # 80% train, 20% test; reproducible split
)

y_test = y_test.astype(int)  # Convert to integers for evaluation metrics

print("\nX_test columns:", X_test.columns.tolist())
print("X_test shape:", X_test.shape)

# ============================================================================
# PIPELINE MODEL EVALUATION
# ============================================================================

print("\n" + "="*60)
print("📊 ORIGINAL PIPELINE MODEL EVALUATION")
print("="*60)

# Load the trained pipeline which includes preprocessing + model
try:
    pipeline = load("models/titanic_pipeline.pkl")     # Load serialized pipeline with joblib
    print("✅ Original pipeline loaded successfully!")
    
    # Check what the pipeline expects
    if hasattr(pipeline, 'feature_names_in_'):
        print("Pipeline expects features:", pipeline.feature_names_in_)
    
except FileNotFoundError:
    print("❌ Original pipeline file not found. Please ensure 'models/titanic_pipeline.pkl' exists.")
    pipeline = None

if pipeline is not None:
    try:
        y_pred = pipeline.predict(X_test)                 # Get predicted class labels
        print("✅ Predictions generated successfully!")
        
        # 🔍 Print classification evaluation metrics
        print(f"\nAccuracy:  {accuracy_score(y_test, y_pred):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
        print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")

        # --- Confusion Matrix Plot ---
        cm = confusion_matrix(y_test, y_pred)
        
        # Get class labels from the pipeline or use default
        if hasattr(pipeline, 'classes_'):
            class_labels = pipeline.classes_
        else:
            class_labels = ['Not Survived', 'Survived']
        
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        disp.plot(cmap="Blues", values_format="d")
        plt.title("Confusion Matrix - Original Pipeline")
        plt.tight_layout()
        plt.savefig("plots/confusion_matrix_original.png", dpi=300, bbox_inches='tight')
        plt.close()

        # --- ROC Curve Plot ---
        # Check if pipeline supports probability prediction
        if hasattr(pipeline, 'predict_proba'):
            y_probs = pipeline.predict_proba(X_test)[:, 1]  # Probabilities for positive class
            
            fpr, tpr, thresholds = roc_curve(y_test, y_probs)
            roc_auc = auc(fpr, tpr)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f"Original Pipeline (AUC = {roc_auc:.3f})", color="darkorange", linewidth=2)
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve - Original Pipeline")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("plots/roc_curve_original.png", dpi=300, bbox_inches='tight')
            plt.close()
        else:
            print("⚠️  Original pipeline doesn't support probability prediction. Skipping ROC curve.")

        # --- Classification Report ---
        print("\n📋 DETAILED CLASSIFICATION REPORT (Original Pipeline):")
        print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

    except Exception as e:
        print(f"❌ Error during prediction with original pipeline: {e}")

# ============================================================================
# SVM PIPELINE MODEL EVALUATION
# ============================================================================

print("\n" + "="*60)
print("📊 SVM PIPELINE MODEL EVALUATION")
print("="*60)

# Load the SVM pipeline
try:
    svm_pipeline = load("models/svm_titanic_pipeline.pkl")
    print("✅ SVM pipeline loaded successfully!")
    
    # Check what the SVM pipeline expects
    if hasattr(svm_pipeline, 'feature_names_in_'):
        print("SVM Pipeline expects features:", svm_pipeline.feature_names_in_)
    
except FileNotFoundError:
    print("❌ SVM pipeline file not found.")
    print("Please run the SVM pipeline creation script first to create 'models/svm_titanic_pipeline.pkl'")
    svm_pipeline = None

if svm_pipeline is not None:
    try:
        # Use the same test data format
        y_pred_svm = svm_pipeline.predict(X_test)
        y_probs_svm = svm_pipeline.predict_proba(X_test)[:, 1]
        
        print("✅ SVM predictions generated successfully!")
        
        # SVM Evaluation Metrics
        print(f"\nAccuracy:  {accuracy_score(y_test, y_pred_svm):.4f}")
        print(f"Precision: {precision_score(y_test, y_pred_svm):.4f}")
        print(f"Recall:    {recall_score(y_test, y_pred_svm):.4f}")
        print(f"F1 Score:  {f1_score(y_test, y_pred_svm):.4f}")

        # SVM Confusion Matrix
        cm_svm = confusion_matrix(y_test, y_pred_svm)
        disp_svm = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=['Not Survived', 'Survived'])
        disp_svm.plot(cmap="Purples", values_format="d")
        plt.title("Confusion Matrix - SVM Pipeline")
        plt.tight_layout()
        plt.savefig("plots/confusion_matrix_svm_pipeline.png", dpi=300, bbox_inches='tight')
        plt.close()

        # SVM ROC Curve
        fpr_svm, tpr_svm, _ = roc_curve(y_test, y_probs_svm)
        roc_auc_svm = auc(fpr_svm, tpr_svm)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr_svm, tpr_svm, label=f"SVM Pipeline (AUC = {roc_auc_svm:.3f})", color="green", linewidth=2)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve - SVM Pipeline")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("plots/roc_curve_svm_pipeline.png", dpi=300, bbox_inches='tight')
        plt.close()

        # SVM Classification Report
        print("\n📋 SVM PIPELINE DETAILED CLASSIFICATION REPORT:")
        print(classification_report(y_test, y_pred_svm, target_names=['Not Survived', 'Survived']))
        
    except Exception as e:
        print(f"❌ Error during SVM pipeline evaluation: {e}")

# ============================================================================
# MODEL COMPARISON
# ============================================================================

if pipeline is not None and svm_pipeline is not None:
    print("\n" + "="*60)
    print("📊 MODEL COMPARISON")
    print("="*60)
    
    try:
        # Get predictions from both models
        y_pred_orig = pipeline.predict(X_test)
        y_pred_svm = svm_pipeline.predict(X_test)
        
        # Calculate metrics for comparison
        orig_accuracy = accuracy_score(y_test, y_pred_orig)
        svm_accuracy = accuracy_score(y_test, y_pred_svm)
        
        orig_f1 = f1_score(y_test, y_pred_orig)
        svm_f1 = f1_score(y_test, y_pred_svm)
        
        print(f"Original Pipeline - Accuracy: {orig_accuracy:.4f}, F1: {orig_f1:.4f}")
        print(f"SVM Pipeline      - Accuracy: {svm_accuracy:.4f}, F1: {svm_f1:.4f}")
        
        if svm_accuracy > orig_accuracy:
            print("🏆 SVM Pipeline performs better!")
        elif orig_accuracy > svm_accuracy:
            print("🏆 Original Pipeline performs better!")
        else:
            print("🤝 Both pipelines perform equally well!")
            
        # Combined ROC Curve
        if hasattr(pipeline, 'predict_proba'):
            y_probs_orig = pipeline.predict_proba(X_test)[:, 1]
            y_probs_svm = svm_pipeline.predict_proba(X_test)[:, 1]
            
            fpr_orig, tpr_orig, _ = roc_curve(y_test, y_probs_orig)
            fpr_svm, tpr_svm, _ = roc_curve(y_test, y_probs_svm)
            
            auc_orig = auc(fpr_orig, tpr_orig)
            auc_svm = auc(fpr_svm, tpr_svm)
            
            plt.figure(figsize=(10, 6))
            plt.plot(fpr_orig, tpr_orig, label=f"Original Pipeline (AUC = {auc_orig:.3f})", color="darkorange", linewidth=2)
            plt.plot(fpr_svm, tpr_svm, label=f"SVM Pipeline (AUC = {auc_svm:.3f})", color="green", linewidth=2)
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.7)
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve Comparison")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("plots/roc_curve_comparison.png", dpi=300, bbox_inches='tight')
            plt.close()
            
    except Exception as e:
        print(f"❌ Error during model comparison: {e}")

print("\n✅ Evaluation completed! Check the 'plots' directory for visualization files.")
print("📁 Generated files:")
for file in os.listdir("plots"):
    if file.endswith('.png'):
        print(f"   - plots/{file}")