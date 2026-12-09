import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_score,recall_score,f1_score,accuracy_score,confusion_matrix,ConfusionMatrixDisplay,classification_report)
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC #Support vectore classifier
import joblib
import os

heart_desease=fetch_ucirepo(id=45)# id=45 identifies the Heart Disease dataset in the UCI repository.

x=heart_desease.data.features
y=heart_desease.data.targets

print("DataSet loaded successfully!")

print("\nFeatures shape:", x.shape)
print("Target shape:", y.shape)

print(x.head())
print(y.head())

print("Dataset Info: ")
print(x.info())

print("Statistical Summary: ")
print(x.describe())

print("Missing values: ")
print(x.isnull().sum())

print("Target Distribution: ")
print(y["num"].value_counts().sort_index())



#=============Handling Missing Values==============

print("Missing values Before cleaning: ")
print(x.isnull().sum())


print("\nMissing values after cleaning:")
print(x.isnull().sum())

# Converting into 0....4 to values 0/1 for heart disease classes(no-0,yes-1)

y=(y["num"]>0).astype(int)

print("Updated Target distribution: ")
print(y.value_counts())

x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#It helps preserve the proportion of both target classes in the training and testing sets.

# SimpleImputer – handles missing values.
# StandardScaler – scales numerical features.
# LogisticRegression – trains the classifier.

logistic_model=Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler()),
    ("classifier",LogisticRegression(max_iter=1000))
])
#"max_iter specifies the maximum number of iterations allowed for the optimization 
# algorithm to find the optimal model parameters."

# Train the model
logistic_model.fit(x_train,y_train)

print("Logistic Regression model trained successfully!")



y_pred=logistic_model.predict(x_test)


print("\nActual values:")
print(y_test.values[:10])

print("\nPredicted values:")
print(y_pred[:10])

print("Accuracy Score: ",accuracy_score(y_test,y_pred)*100)

print("Classification report: ",classification_report(y_test,y_pred))

#=====Confusion Matrix of Logistic Regression========

cm=confusion_matrix(y_test,y_pred)

print("Confusion Matrix: ")
print(cm)
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Disease","Disease"]
)
disp.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.show()

'''
    Actual ↓ / Predicted →	No Disease (0)	Disease (1)
            No Disease (0)	    27	            6
            Disease (1)	        2	            26
'''

'''
    Precision: When the model predicts Disease, how often is it correct?
    
        Precision = {TP}/{TP+FP}
        
    Recall: Out of all actual Disease records, how many did the model identify?
'''

random_forest_model=Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

random_forest_model.fit(x_train,y_train)

print("Random Forest trained successfully!")

rf_pred=random_forest_model.predict(x_test)

print("Actual values:")
print(y_test.values[:10])

print("\nRandom Forest predictions:")
print(rf_pred[:10])

print("Accuracy Score: ",accuracy_score(y_test,rf_pred)*100)

print("Classification report: ",classification_report(y_test,rf_pred))

#=====Confusion Matrix of Random FOrest Model========

cm_rf=confusion_matrix(y_test,rf_pred)

print("Confusion Matrix Randome Forest: ")
print(cm_rf)
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["No Disease","Disease"]
)
disp.plot(cmap="Greens")
plt.title("Random Forest Model - Confusion Matrix")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Logistic Regression
ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Disease", "Disease"]
).plot(ax=axes[0], cmap="Blues", colorbar=False)

axes[0].set_title("Logistic Regression")

# Random Forest
ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["No Disease", "Disease"]
).plot(ax=axes[1], cmap="Greens", colorbar=False)

axes[1].set_title("Random Forest")

plt.tight_layout()
plt.show()

#RF - bestmodel

#==================SVM(Suppport vector Machine)===================
'''
#SVM is a supervised machine learning algorithm used for classification.

#SVM learns from previously labelled emails and finds a boundary that separates these two categories.

#SVM tries to draw a line (called a hyperplane) that separates the two classes.

It chooses the line that creates the maximum margin between the two classes.

What is a margin?

Margin is the distance between the decision boundary and the closest data points from each class.

A larger margin generally means:
- Better separation between classes.
- More room between the boundary and nearby training points.
- Potentially better generalization to unseen data.

What are Support Vectors?
Support vectors are the data points closest to the separating boundary.

They are important because they determine the position of the optimal boundary.


3. What if a straight line cannot separate the classes?
Sometimes data is not linearly separable.

This is where Kernel Trick comes into play.
4. What is the Kernel Trick?
The Kernel Trick helps SVM handle data that cannot be separated using a straight line in its original feature space.

It allows SVM to create more complex decision boundaries by implicitly mapping data into a higher-dimensional space.

Think of it this way:
- Linear kernel: Separates data using a straight boundary.
- Non-linear kernel: Helps create curved or more complex boundaries.
'''

svm_model=Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier",SVC(kernel="rbf",random_state=42))
])

svm_model.fit(x_train,y_train)

svm_pred=svm_model.predict(x_test)

print("SVM Accuracy: ",accuracy_score(y_test,svm_pred))
print("SVM classification report:\n",classification_report(
    y_test,
    svm_pred
))

#==========Confusion matrix=========

cm_svm=confusion_matrix(y_test,svm_pred)
print(cm_svm)
disp=ConfusionMatrixDisplay(
    confusion_matrix=cm_svm,
    display_labels=["No Disease", "Disease"]
).plot(cmap="Oranges")

plt.title("SVM Confusion Matrix")
plt.show()


#===============Final Comparision===============

results = {
    "Model": ["Logistic Regression", "Random Forest", "SVM"],
    "Accuracy":[
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, svm_pred)        
    ],
     "Precision": [
        precision_score(y_test, y_pred),
        precision_score(y_test, rf_pred),
        precision_score(y_test, svm_pred)
    ],
     "F1 Score": [
        f1_score(y_test, y_pred),
        f1_score(y_test, rf_pred),
        f1_score(y_test, svm_pred)
    ]
}

results_df = pd.DataFrame(results)
print(results_df.round(3))

#======visualizing==========

results_df.set_index("Model").plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

#======Model saving=========
os.makedirs("models",exist_ok="True")

joblib.dump(logistic_model, "models/logistic_regression.pkl")

joblib.dump(random_forest_model, "models/random_forest.pkl")

joblib.dump(svm_model, "models/svm_model.pkl")

print("All models saved successfully!")