# Credit Scoring Model

A machine learning classification project that predicts whether a credit
applicant is classified as having **good** or **bad** credit using the
`credit-g` dataset from OpenML.

The project compares two classification algorithms:

-   Logistic Regression
-   Random Forest Classifier

The goal is to build and evaluate both models using the same
preprocessing and train/test split, then compare their performance using
accuracy, precision, recall, F1-score, and ROC-AUC.

## Project Overview

This project follows a typical supervised machine learning workflow:

1.  Load the `credit-g` dataset from OpenML.
2.  Explore the dataset and inspect its features and target.
3.  Separate input features (`X`) and target labels (`y`).
4.  Map the target values to numeric labels.
5.  Split the data into training and testing sets.
6.  Preprocess numerical and categorical features.
7.  Train Logistic Regression and Random Forest models.
8.  Evaluate both models using classification metrics and confusion
    matrices.
9.  Compare the results.
10. Save the trained model(s) using Joblib.

## Dataset

**Dataset:** `credit-g`\
**Source:** OpenML

The dataset is loaded using:

``` python
from sklearn.datasets import fetch_openml

credit = fetch_openml(
    name="credit-g",
    version=1,
    as_frame=True
)
```

The target column is `class`. Its values are mapped as follows:

  Original class     Encoded label Meaning
  ---------------- --------------- -------------
  `good`                         0 Good credit
  `bad`                          1 Bad credit

In this project, **bad credit (label 1) is treated as the positive
class**. This matters when interpreting precision, recall, F1-score, and
the confusion matrix.

## Technologies and Libraries

-   **Python** -- programming language.
-   **Pandas** -- loading and working with tabular data.
-   **NumPy** -- numerical operations.
-   **Matplotlib** -- data visualization.
-   **Seaborn** -- statistical visualizations.
-   **scikit-learn** -- dataset loading, preprocessing, model training,
    and evaluation.
-   **Joblib** -- saving trained models.

Install the required libraries with:

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

## Data Preparation

### 1. Separate features and target

The input columns are stored in `X`, and the `class` target is stored in
`y`. The target is encoded so that `good` becomes `0` and `bad` becomes
`1`.

### 2. Train/test split

The dataset is divided into training and testing sets using:

``` python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

-   **Test size:** 20%
-   **Random state:** 42, to make the split reproducible.
-   **Stratification:** preserves the class proportions in the training
    and testing sets.

### 3. Preprocessing numerical and categorical features

The project uses separate preprocessing for numerical and categorical
columns, combined with a `ColumnTransformer` and model `Pipeline`.

  ------------------------------------------------------------------------------------------
  Feature type            Preprocessing                              Purpose
  ----------------------- ------------------------------------------ -----------------------
  Numerical               Median imputation                          Fills missing values
                                                                     using the median

  Numerical               `StandardScaler`                           Scales numerical values

  Categorical             Most-frequent imputation                   Fills missing values
                                                                     using the most frequent
                                                                     category

  Categorical             `OneHotEncoder(handle_unknown="ignore")`   Converts categories
                                                                     into numeric indicator
                                                                     features and handles
                                                                     categories not seen
                                                                     during fitting
  ------------------------------------------------------------------------------------------

Using a pipeline keeps preprocessing and model fitting together. The
preprocessing steps are fitted using the training data as part of the
pipeline, then applied to the test data for evaluation.

## Models

Two classification models are trained and compared.

### 1. Logistic Regression

``` python
LogisticRegression(max_iter=1000)
```

Logistic Regression is a classification algorithm that estimates the
probability of an input belonging to a class. The `max_iter=1000`
setting allows up to 1,000 iterations for the model to converge.

### 2. Random Forest Classifier

``` python
RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
```

Random Forest is an ensemble learning algorithm that combines
predictions from multiple decision trees.

-   `n_estimators=100`: uses 100 trees.
-   `random_state=42`: makes the model's randomized behavior
    reproducible.
-   `class_weight="balanced"`: adjusts class weights based on the class
    frequencies in the training data.

## Evaluation Metrics

Both models are evaluated using the same test data.

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  Accuracy                            Proportion of all predictions that
                                      are correct

  Precision                           Of the applicants predicted as bad
                                      credit, the proportion actually
                                      labelled bad credit

  Recall                              Of all applicants actually labelled
                                      bad credit, the proportion
                                      identified by the model

  F1-score                            Harmonic mean of precision and
                                      recall

  ROC-AUC                             Measures how well the model
                                      separates the two classes across
                                      classification thresholds
  -----------------------------------------------------------------------

Because `bad` credit is encoded as the positive class (`1`), precision
and recall refer to the model's identification of bad-credit cases.

The project also uses classification reports and confusion matrices to
inspect model performance beyond the overall accuracy.

## Model Comparison Results

The following are the recorded results from the project:

  Metric        Logistic Regression   Random Forest
  ----------- --------------------- ---------------
  Accuracy                 0.780000        0.770000
  Precision                0.666667        0.616667
  Recall                   0.533333        0.616667
  F1-score                 0.592593        0.616667
  ROC-AUC                  0.804048        0.803929

### Comparison

-   **Logistic Regression** achieved higher accuracy and precision in
    this run.
-   **Random Forest** achieved higher recall and F1-score.
-   The ROC-AUC values were very close.

Since bad credit is the positive class, the Random Forest's higher
recall means it identified a larger proportion of the actual bad-credit
cases in this evaluation. The preferred model depends on the relative
importance of different prediction errors; the metrics should be
considered together rather than selecting a model using accuracy alone.

## Project Workflow

``` text
Load credit-g dataset from OpenML
             |
             v
Explore the dataset
             |
             v
Separate features and target
             |
             v
Encode target: good = 0, bad = 1
             |
             v
Train/test split (80% / 20%)
             |
             v
Preprocess numerical and categorical features
             |
             v
Train Logistic Regression and Random Forest
             |
             v
Evaluate both models
             |
             v
Compare metrics and confusion matrices
             |
             v
Save trained model(s) using Joblib
```

## Running the Project

1.  Open the project folder in VS Code.

2.  Create and activate a Python virtual environment if you use one.

3.  Install the dependencies:

    ``` bash
    pip install pandas numpy matplotlib seaborn scikit-learn joblib
    ```

4.  Run the Python script containing the project implementation:

    ``` bash
    python main.py
    ```

    If your script has a different filename, use that filename instead.

The dataset is fetched from OpenML by the code, so an internet
connection is needed when it is not already available in the local
scikit-learn cache.

## Notes

-   The reported metrics are the results recorded during this project's
    evaluation. They may differ if the data split, preprocessing, model
    settings, library versions, or implementation changes.
-   This is an educational machine learning project using a public
    dataset. Its predictions should not be used as the sole basis for
    real credit or lending decisions.

------------------------------------------------------------------------

**Project:** Credit Scoring Model\
**Dataset:** OpenML `credit-g`\
**Models:** Logistic Regression and Random Forest Classifier
