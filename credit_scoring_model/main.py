# Formatted of below

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
# Logistic Regression is a supervised Machine Learning algorithm
# used for classification.

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,       # Measures the percentage of total predictions that are correct.
                          # Acc = Correct Predictions / Total Predictions

    precision_score,      # Measures how many customers predicted as a particular
                          # class actually belong to that class (good/bad).
                          # P = TP / (TP + FP)

    recall_score,         # Measures how many actual positive cases the model
                          # successfully identified.
                          # Recall = TP / (TP + FN)

    f1_score,             # Combines Precision and Recall into a single score.
                          # F1 = 2 * (Precision * Recall) / (Precision + Recall)

    roc_auc_score,        # Measures how well the model distinguishes between
                          # two classes across different classification thresholds.

    classification_report, # Generates a complete performance report
                           # of the classification model.

    confusion_matrix,    # Shows how many predictions were correct and
                         # incorrect for each class.

    ConfusionMatrixDisplay # Displays the confusion matrix visually.
)


# ==========================================================
# 1. LOAD DATASET
# ==========================================================

credit = fetch_openml(
    name="credit-g",
    version=1,
    as_frame=True
)

df = credit.frame.copy()

print("Dataset Loaded Successfully!")
print(df.head())


# ==========================================================
# 2. UNDERSTANDING DATASET
# ==========================================================

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================================
# 3. TARGET COLUMN DISTRIBUTION
# ==========================================================

# Count number of good or bad credit records.

print("\nCredit Status Distribution:")
print(df["class"].value_counts())

print("\nCredit Status Percentage:")
print(df["class"].value_counts(normalize=True) * 100)


# ==========================================================
# 4. DATA VISUALIZATION
# ==========================================================

# 1. Credit Status Distribution

plt.figure(figsize=(6, 4))

'''figsize=(6, 4) sets the chart dimensions.
- 6 = width (inches).
- 4 = height (inches).
Purpose: Controls the size of the graph.'''

sns.countplot(data=df, x="class")

# countplot() -> Counts how many times each category
# (Good, Bad) appears.

plt.title("Credit Status Distribution")
plt.xlabel("Credit Status (Good/Bad)")
plt.ylabel("Number of Customers")

plt.show()


# 2. Age Distribution

plt.figure(figsize=(7, 4))

sns.histplot(
    data=df,
    x="age",
    bins=15,
    kde=True
)
# kde=True -> Displays a smooth density curve on the histogram.

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")

plt.show()


# 3. Credit Amount Distribution

plt.figure(figsize=(7, 4))

sns.histplot(
    data=df,
    x="credit_amount",
    bins=25,
    kde=True
)

plt.title("Credit Amount Distribution")
plt.xlabel("Credit Amount")
plt.ylabel("Count")

plt.show()


# ==========================================================
# 5. PREPARE DATA FOR MACHINE LEARNING
# ==========================================================

X = df.drop("class", axis=1)

y = df["class"].map({
    "good": 0,
    "bad": 1
})

# 0 = Good Credit
# 1 = Bad Credit

# Identify numerical and categorical features.

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


# ==========================================================
# 6. TRAIN-TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==========================================================
# 7. DATA PREPROCESSING PIPELINE
# ==========================================================

# Numerical Pipeline

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    # 1. SimpleImputer -> Fills missing values using the median.

    ("scaler", StandardScaler())
    # 2. StandardScaler -> Standardizes numerical values.
])


# Categorical Pipeline

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    # Fills missing categorical values using the most frequent value.

    ("encoder", OneHotEncoder(handle_unknown="ignore"))
    # OneHotEncoder -> Converts categorical values into numerical format.
    # handle_unknown="ignore" -> Handles categories not seen during training.
])


# Combine both pipelines.

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# ==========================================================
# 8. LOGISTIC REGRESSION MODEL
# ==========================================================

lr_model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train the model.

lr_model.fit(X_train, y_train)

# Make predictions.

lr_predictions = lr_model.predict(X_test)


# Performance Evaluation

print("\n========== LOGISTIC REGRESSION RESULTS ==========")

print("Accuracy:",
      accuracy_score(y_test, lr_predictions))

print("Precision:",
      precision_score(y_test, lr_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, lr_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, lr_predictions, zero_division=0))


# Evaluate using predicted probabilities.

print("ROC-AUC:",
      roc_auc_score(
          y_test,
          lr_model.predict_proba(X_test)[:, 1]
      ))


# Classification Report

print("\nLogistic Regression Classification Report:")

print(classification_report(
    y_test,
    lr_predictions,
    target_names=["Good Credit", "Bad Credit"],
    zero_division=0
))


# ==========================================================
# 9. RANDOM FOREST MODEL
# ==========================================================

rf_model = Pipeline([
    ("preprocessing", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        # n_estimators=100 -> Creates 100 decision trees.

        random_state=42,
        class_weight="balanced"
        # class_weight="balanced" -> Adjusts class weights
        # according to the frequency of each class.
    ))
])


# Train Model

rf_model.fit(X_train, y_train)


# Make Predictions

rf_predictions = rf_model.predict(X_test)


# Performance Evaluation

print("\n========== RANDOM FOREST RESULTS ==========")

print("Accuracy:",
      accuracy_score(y_test, rf_predictions))

print("Precision:",
      precision_score(y_test, rf_predictions, zero_division=0))

print("Recall:",
      recall_score(y_test, rf_predictions, zero_division=0))

print("F1 Score:",
      f1_score(y_test, rf_predictions, zero_division=0))


# Evaluate using predicted probabilities.

print("ROC-AUC:",
      roc_auc_score(
          y_test,
          rf_model.predict_proba(X_test)[:, 1]
      ))


# Classification Report

print("\nRandom Forest Classification Report:")

print(classification_report(
    y_test,
    rf_predictions,
    target_names=["Good Credit", "Bad Credit"],
    zero_division=0
))


# ==========================================================
# 10. COMPARING BOTH MODELS
# ==========================================================

print("\n========== MODEL COMPARISON ==========")


def evaluate_model(model, X_test, y_test):

    # Generate predictions.

    pred = model.predict(X_test)

    # Generate predicted probabilities.

    prob = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, pred),

        "Precision": precision_score(
            y_test, pred, zero_division=0
        ),

        "Recall": recall_score(
            y_test, pred, zero_division=0
        ),

        "F1 Score": f1_score(
            y_test, pred, zero_division=0
        ),

        "ROC-AUC": roc_auc_score(
            y_test, prob
        )
    }


# Evaluate both models.

lr_results = evaluate_model(
    lr_model, X_test, y_test
)

rf_results = evaluate_model(
    rf_model, X_test, y_test
)


# Create comparison DataFrame.

comparison = pd.DataFrame({
    "Logistic Regression": lr_results,
    "Random Forest": rf_results
})

print(comparison)



# ==========================================
# 11. CONFUSION MATRIX COMPARISON
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Logistic Regression Confusion Matrix

cm_lr = confusion_matrix(y_test, lr_predictions)

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Good", "Bad"],
    yticklabels=["Good", "Bad"],
    ax=axes[0]
)

axes[0].set_title("Logistic Regression Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")


# Random Forest Confusion Matrix

cm_rf = confusion_matrix(y_test, rf_predictions)

sns.heatmap(
    cm_rf,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Good", "Bad"],
    yticklabels=["Good", "Bad"],
    ax=axes[1]
)

axes[1].set_title("Random Forest Confusion Matrix")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")


# Display both confusion matrices together

plt.tight_layout()
plt.show()


# ==========================================================
# 13. UNDERSTANDING RECALL
# ==========================================================

'''
Recall tells us how many actual positive cases our model
successfully identifies.

In our project:
- Positive class (1) = Bad credit.
- Negative class (0) = Good credit.

Formula:

Recall = TP / (TP + FN)

Where:
- TP = Actual bad-credit cases correctly predicted as bad.
- FN = Actual bad-credit cases incorrectly predicted as good.

Example:

Suppose there are 30 actual bad-credit customers.

Our model identifies 18 correctly and misses 12.

Recall = 18 / (18 + 12) = 0.60

Recall = 60%

That means our model identifies 60% of the actual
bad-credit cases.
'''


# ==========================================================
# 14. UNDERSTANDING ROC-AUC
# ==========================================================

'''
ROC-AUC measures how well a model distinguishes between
two classes across different classification thresholds.

ROC stands for Receiver Operating Characteristic.

AUC stands for Area Under the Curve.

ROC uses two measurements:

- True Positive Rate (TPR) = Recall.
- False Positive Rate (FPR) = Proportion of actual negative
  cases incorrectly predicted as positive.

TPR = TP / (TP + FN)

FPR = FP / (FP + TN)

The ROC curve plots TPR against FPR at different
classification thresholds.

ROC-AUC interpretation:

1.00  -> Perfect separation.

0.80  -> Good discrimination.

0.70  -> Moderate discrimination.

0.50  -> No better than random ranking.

Below 0.50 -> Worse than random ranking.

These are general interpretation guidelines,
not universal grading boundaries.

For example, an ROC-AUC of 0.80 means that the model
has about an 80% chance of ranking a randomly selected
positive case above a randomly selected negative case.

It does not mean the model has 80% accuracy.
'''


# ==========================================================
# 15. FINAL PROJECT MESSAGE
# ==========================================================

print("\n========================================")
print("CREDIT SCORING MODEL COMPLETED!")
print("========================================")

print("Models Trained:")
print("1. Logistic Regression")
print("2. Random Forest")

print("\nEvaluation Metrics:")
print("1. Accuracy")
print("2. Precision")
print("3. Recall")
print("4. F1 Score")
print("5. ROC-AUC")

print("\nClassification Reports Generated.")
print("Both Confusion Matrices Generated.")

print("\nProject Execution Completed Successfully!")


# ==========================================
# 16. SAVE TRAINED MACHINE LEARNING MODELS
# ==========================================

import joblib
import os

# Create a folder named "models"
# exist_ok=True prevents an error if the folder already exists.

os.makedirs("models",exist_ok=True)

# 1. Save Logistic Regression Model

joblib.dump(
    lr_model,
    "models/logistic_regression_model.joblib"
)

print("Logistic Regression Model Saved Successfully!")

# 2. Save Random Forest Model

joblib.dump(
    rf_model,
    "models/random_forest_model.joblib"
)

print("Random Forest Model Saved Successfully!")

print("\nBoth Machine Learning Models Saved Successfully!")