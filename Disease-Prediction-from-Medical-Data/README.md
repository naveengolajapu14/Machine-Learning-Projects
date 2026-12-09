# Disease Prediction Using Machine Learning

## Project Overview

This project explores machine-learning classification models using the **UCI Heart Disease dataset**. The goal is to predict whether a record belongs to the *No Disease* class or the *Disease* class.

The project trains and compares three classification algorithms:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

> **Important:** This is an educational machine-learning project. It is not a medical device and must not be used to diagnose, screen, or make treatment decisions for anyone.

## Dataset

- **Source:** [UCI Machine Learning Repository – Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Dataset ID:** 45
- **Records:** 303
- **Input features:** 13
- **Original target:** `num`, with values from 0 to 4.

For this binary-classification experiment, the target is transformed as follows:

- `0` → No Disease
- `1`, `2`, `3`, or `4` → Disease

The dataset includes attributes such as age, sex, chest-pain type, resting blood pressure, cholesterol, maximum heart rate, exercise-induced angina, and other clinical measurements. Refer to the UCI dataset page for the full attribute descriptions and dataset terms.

## Project Structure

```text
Disease-Prediction-from-Medical-Data/
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── svm_model.pkl
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

The `models/` directory is created by the training script when the models are saved. A `data/` directory is optional because the dataset is fetched using `ucimlrepo`.

## Requirements

- Python 3.10 or later
- Internet connection when downloading the dataset for the first time

Install the required packages:

```bash
pip install -r requirements.txt
```

## How to Run

1. Clone or download this repository.
2. Open the project folder in VS Code or a terminal.
3. Create and activate a virtual environment (recommended).
4. Install the dependencies using the command above.
5. Run the training and evaluation script:

```bash
python main.py
```

The script fetches the dataset, prepares the binary target, splits the data into training and testing sets, trains the three models, evaluates their predictions, and saves the fitted pipelines in the `models/` directory.

## Data Preparation and Model Workflow

1. Load the UCI Heart Disease dataset.
2. Separate the 13 input features from the target.
3. Convert the original target into a binary target (`0` = No Disease, `1` = Disease).
4. Split the data into training and testing subsets.
5. Handle missing feature values using median imputation inside each model pipeline. This ensures the imputer is fitted on training data rather than the full dataset.
6. Scale features for Logistic Regression and SVM. Random Forest does not require feature scaling.
7. Train and evaluate the models.

## Models

### Logistic Regression

A linear classification algorithm used as a baseline model. Its pipeline includes median imputation, standard scaling, and Logistic Regression.

### Random Forest

An ensemble algorithm that combines predictions from multiple decision trees. Its pipeline includes median imputation and a Random Forest classifier.

### Support Vector Machine (SVM)

A classification algorithm that aims to find a decision boundary with a large margin between classes. Its pipeline includes median imputation, standard scaling, and an SVM classifier using the RBF kernel.

## Evaluation

The models are evaluated using:

- **Accuracy:** Fraction of all test predictions that are correct.
- **Precision:** Of the samples predicted as a class, the fraction that truly belongs to that class.
- **Recall:** Of the actual samples in a class, the fraction correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion matrix:** Counts of true negatives, false positives, false negatives, and true positives.

### Recorded Test Results

The following accuracy values were recorded during this project on a 61-record test set:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 86.89% |
| Random Forest | 88.52% |
| SVM | 85.25% |

Random Forest achieved the highest accuracy in this particular split. The difference is small, and the test set is limited in size; these results do not prove that Random Forest will always perform better. Metrics can vary with the data split and model settings.

### Confusion Matrices

The recorded confusion matrices use rows for actual classes and columns for predicted classes, with class order `[0, 1]`:

**Logistic Regression**

```text
[[27, 6],
 [ 2, 26]]
```

**Random Forest**

```text
[[28, 5],
 [ 2, 26]]
```

**SVM**

```text
[[27, 6],
 [ 3, 25]]
```

## Saved Models

The training script saves the fitted preprocessing-and-classifier pipelines using Joblib:

- `models/logistic_regression.pkl`
- `models/random_forest.pkl`
- `models/svm_model.pkl`

Because preprocessing is included in each saved pipeline, new input data must contain the same 13 feature columns with the same names and compatible representations used during training.

Example of loading a saved model:

```python
import joblib

model = joblib.load("models/random_forest.pkl")
```

Do not use a saved model to make real medical decisions.

## Reproducibility Notes

The train/test split and model configurations use fixed random seeds where configured. Re-running the script with the same dataset version, package versions, and code should make the experiment easier to reproduce. Exact results may differ if the dataset, software versions, or code changes.

## Limitations

- The dataset contains only 303 records.
- The reported evaluation uses one train/test split.
- Accuracy alone is not sufficient to judge a medical classification model.
- Dataset labels and features do not represent every patient population.
- The model has not been clinically validated.

## Author

Add your name, course, institution, or internship details here if you want them displayed in the public repository.
