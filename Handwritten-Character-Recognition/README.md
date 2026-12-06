# Handwritten Digit Recognition Using CNN

A handwritten digit classification project built with **Python**,
**TensorFlow/Keras**, **NumPy**, **Matplotlib**, and **scikit-learn**.
The project uses the **MNIST dataset** to train a Convolutional Neural
Network (CNN) that recognizes handwritten digits from **0 to 9**.

## Project Overview

The goal of this project is to classify grayscale images of handwritten
digits. Each MNIST image is 28 × 28 pixels and represents one digit.

The project workflow includes:

1.  Loading and exploring the MNIST dataset.
2.  Preprocessing the images.
3.  Building a CNN using Keras Sequential API.
4.  Compiling and training the model.
5.  Saving the trained model in `.keras` format.
6.  Loading the saved model for evaluation and prediction.
7.  Visualizing predictions.
8.  Evaluating classification performance with a confusion matrix and
    classification report.

## Dataset

This project uses the MNIST dataset provided by TensorFlow/Keras:

``` python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

The dataset contains:

  Split        Number of images
  ---------- ------------------
  Training               60,000
  Testing                10,000

Each image is a 28 × 28 grayscale image. The labels are integer values
from 0 to 9.

## Technologies and Libraries

-   **Python** -- programming language.
-   **TensorFlow / Keras** -- building, training, saving, and loading
    the CNN.
-   **NumPy** -- numerical operations and array handling.
-   **Matplotlib** -- displaying digit images and prediction
    visualizations.
-   **scikit-learn** -- confusion matrix and classification report.

Install the required libraries with:

``` bash
pip install tensorflow numpy matplotlib scikit-learn
```

## Data Preprocessing

The code applies two preprocessing steps to the training and test
images.

### 1. Normalization

Pixel values are divided by `255.0`, changing their range from `0–255`
to `0–1`.

``` python
X_train = X_train / 255.0
X_test = X_test / 255.0
```

### 2. Reshaping

A channel dimension is added because the CNN receives grayscale images
with one channel.

``` python
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)
```

The resulting shapes are:

-   Training images: `(60000, 28, 28, 1)`
-   Testing images: `(10000, 28, 28, 1)`

## CNN Architecture

The model is created using `tf.keras.Sequential`, with layers stacked in
the following order:

  -----------------------------------------------------------------------
  Layer                   Configuration           Purpose
  ----------------------- ----------------------- -----------------------
  Input                   `(28, 28, 1)`           Receives a 28 × 28
                                                  grayscale image

  Conv2D                  32 filters, 3 × 3, ReLU Extracts image features

  MaxPooling2D            2 × 2                   Reduces spatial
                                                  dimensions

  Conv2D                  64 filters, 3 × 3, ReLU Extracts further
                                                  feature patterns

  MaxPooling2D            2 × 2                   Reduces spatial
                                                  dimensions again

  Flatten                 ---                     Converts feature maps
                                                  into a one-dimensional
                                                  vector

  Dense                   64 neurons, ReLU        Learns combinations of
                                                  extracted features

  Dense                   10 neurons, Softmax     Produces probabilities
                                                  for the ten digit
                                                  classes
  -----------------------------------------------------------------------

The convolution layers use the default `valid` padding and default
stride settings. With these settings, the spatial dimensions change as
follows:

``` text
Input                 28 × 28 × 1
First Conv2D          26 × 26 × 32
First MaxPooling      13 × 13 × 32
Second Conv2D         11 × 11 × 64
Second MaxPooling      5 × 5 × 64
Flatten               1600 values
```

The final Dense layer has 10 output neurons because the model classifies
digits 0 through 9. Softmax converts the output into class
probabilities.

## Model Compilation and Training

The model is compiled with:

``` python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

Training uses the following settings:

``` python
history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)
```

-   **Optimizer:** Adam
-   **Loss:** Sparse categorical crossentropy, used with integer class
    labels.
-   **Metric:** Accuracy
-   **Epochs:** 5
-   **Batch size:** 64
-   **Validation split:** 10% of the supplied training data.

## Saving and Loading the Model

After training, the model is saved in Keras format:

``` python
model.save("handwritten_digit_model.keras")
```

The saved model can be loaded later without training it again:

``` python
model = tf.keras.models.load_model("handwritten_digit_model.keras")
```

Keep the `.keras` file in the working directory used by the script, or
provide the correct path when loading it.

## Evaluation and Predictions

The saved model is evaluated using the test images and labels:

``` python
test_loss, test_accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", test_accuracy * 100)
print("Test Loss:", test_loss)
```

Predictions are generated using:

``` python
pred = model.predict(X_test[:10])
```

The model returns class probabilities. `np.argmax()` selects the index
with the highest probability, which is the predicted digit:

``` python
pred_digit = np.argmax(pred[i])
```

The project also visualizes the first ten test images with their actual
and predicted labels using Matplotlib.

## Confusion Matrix and Classification Report

The confusion matrix compares the actual labels with the predicted
labels for the test dataset. Its rows represent actual classes and its
columns represent predicted classes. Values on the diagonal are correct
classifications; values outside the diagonal are misclassifications.

The classification report provides the following metrics for each digit
class:

-   **Precision:** Of the images predicted as a particular digit, the
    proportion that were actually that digit.
-   **Recall:** Of the actual images belonging to a digit, the
    proportion correctly identified.
-   **F1-score:** The harmonic mean of precision and recall.
-   **Support:** The number of actual test samples for that digit.

These metrics are generated with scikit-learn. The prediction labels
used for these reports should cover the full test set, not only the
first ten images used for the sample visualization.

## Project Structure

A suggested layout for the files used in this project is:

``` text
Handwritten-Character-Recognition/
│
├── main.py
├── predict.py
├── handwritten_digit_model.keras
└── README.md
```

-   `main.py` contains the dataset loading, exploration, preprocessing,
    CNN definition, compilation, training, and model saving code.
-   `predict.py` loads the saved model and performs evaluation,
    prediction, and visualization. It can also contain the confusion
    matrix and classification report code.
-   `handwritten_digit_model.keras` is the saved trained model.
-   `README.md` documents the project.

If evaluation or prediction code is still present at the end of
`main.py`, it may also run when `main.py` is executed. Keep the training
and prediction workflows separate if you want to avoid running training
each time you test predictions.

## How to Run

1.  Open the project folder in VS Code.

2.  Create and activate a Python virtual environment if you use one.

3.  Install the required libraries:

    ``` bash
    pip install tensorflow numpy matplotlib scikit-learn
    ```

4.  Run the training script to train and save the model:

    ``` bash
    python main.py
    ```

5.  After the model file has been created, run the prediction/evaluation
    script:

    ``` bash
    python predict.py
    ```

    The prediction script expects `handwritten_digit_model.keras` to be
    available at the path specified in the loading statement.

## Results

The test evaluation previously recorded during this project was:

  Metric            Recorded result
  --------------- -----------------
  Test accuracy              98.95%
  Test loss                  0.0309

These are the results previously observed when evaluating the saved
model. Results may vary if the model is retrained or the code and
environment are changed.

## Project Scope

This project demonstrates an image-classification workflow using a CNN
and the MNIST handwritten digit dataset. It includes data exploration,
preprocessing, model training, saving and loading, test evaluation,
prediction visualization, and classification metrics.

------------------------------------------------------------------------

**Project:** Handwritten Digit Recognition Using CNN\
**Dataset:** MNIST\
**Framework:** TensorFlow / Keras
