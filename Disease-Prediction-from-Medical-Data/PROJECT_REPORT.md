# Project Report: Disease Prediction Using Machine Learning

## 1. Objective

To build and compare three supervised machine-learning classification models using the UCI Heart Disease dataset. The target is converted into a binary label: 0 for No Disease and 1 for Disease.

## 2. Dataset

The experiment uses 303 records and 13 input features from the UCI Heart Disease dataset. The original target `num` ranges from 0 to 4. Values greater than 0 are mapped to class 1.

Source: https://archive.ics.uci.edu/dataset/45/heart+disease

## 3. Methodology

- Loaded the dataset with `ucimlrepo`.
- Converted the original target into a binary classification target.
- Split the dataset into training and test sets.
- Used median imputation inside each model pipeline to avoid fitting preprocessing on the test set.
- Applied standard scaling to Logistic Regression and SVM.
- Trained Logistic Regression, Random Forest, and SVM.
- Evaluated the models using accuracy, classification reports, and confusion matrices.
- Saved the fitted pipelines using Joblib.

## 4. Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 86.89% |
| Random Forest | 88.52% |
| SVM | 85.25% |

Confusion matrices (rows = actual class, columns = predicted class; class order `[0, 1]`):

- Logistic Regression: `[[27, 6], [2, 26]]`
- Random Forest: `[[28, 5], [2, 26]]`
- SVM: `[[27, 6], [3, 25]]`

Random Forest achieved the highest accuracy on this particular test split. Since the test set contains only 61 records, the result should be treated as a small experimental comparison rather than proof of general superiority.

## 5. Conclusion

All three algorithms were successfully trained and evaluated. Random Forest achieved the highest recorded test accuracy (88.52%), followed by Logistic Regression (86.89%) and SVM (85.25%). Further validation using cross-validation, additional data, and careful evaluation would be needed before drawing stronger conclusions.

## 6. Disclaimer

This project is for educational purposes only. It is not clinically validated and must not be used for diagnosis, screening, or treatment decisions.
