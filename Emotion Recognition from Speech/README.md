# Emotion Recognition from Speech

A machine-learning project that classifies speech recordings into one of
eight emotion categories using MFCC audio features and scikit-learn
classifiers.

## Overview

This project uses speech recordings from the **RAVDESS** dataset. It
extracts 13 MFCC coefficients from each recording and summarizes each
coefficient using its mean and standard deviation, producing a
26-feature vector. These features are used to train and evaluate Random
Forest and Support Vector Classifier (SVC) models.

The best result in the experiments was obtained with a tuned SVC using
an RBF kernel.

## Emotion classes

  Label code   Emotion
  ------------ -----------
  01           Neutral
  02           Calm
  03           Happy
  04           Sad
  05           Angry
  06           Fearful
  07           Disgust
  08           Surprised

The emotion code is extracted from the RAVDESS filename for supervised
training. For a new audio file, the trained model predicts the class
from audio features.

## Dataset

-   Dataset: RAVDESS speech recordings
-   Recordings used: 1,440
-   Emotion classes: 8
-   Expected local folder layout:

``` text
Emotion-Recognition-from-Speech/
├── dataset/
│   ├── Actor_01/
│   ├── Actor_02/
│   └── ...
├── main.py
├── emotion_svm_model.pkl
├── label_encoder.pkl
└── README.md
```

Download the dataset from the official RAVDESS project source and place
the speech audio actor folders inside `dataset/`. Follow the dataset's
license and usage terms.

## Methodology

1.  Load WAV recordings with Librosa.
2.  Read emotion labels from RAVDESS filenames.
3.  Extract 13 MFCC coefficients.
4.  Calculate the mean and standard deviation of each coefficient.
5.  Concatenate the statistics into 26 features per recording.
6.  Split data into training and test sets (80/20, stratified).
7.  Train and compare Random Forest and SVC classifiers.
8.  Tune SVC hyperparameters using five-fold GridSearchCV with macro F1.
9.  Evaluate using accuracy, classification report and confusion matrix.
10. Save the best SVC pipeline and label encoder with Joblib.
11. Extract the same features from a new recording and predict its
    emotion.

## Experiments and results

  Experiment                         Test accuracy
  -------------------------------- ---------------
  Random Forest (26 features)               60.07%
  SVM (26 features)                         68.75%
  Tuned SVM (26 features)               **70.49%**
  SVM + PCA                                 65.97%
  SVM + Delta MFCC (52 features)            59.03%

The tuned SVM was the best configuration among the experiments listed
above. The PCA and Delta MFCC experiments did not improve the reported
result.

**Evaluation note:** the reported accuracy comes from a random
stratified test split of this dataset. Because recordings from the same
actors may appear in both training and test sets, this result should not
be interpreted as a speaker-independent score or as expected accuracy on
arbitrary real-world voices.

## Requirements

Python 3.10 or later is recommended. Install the libraries used by the
project:

``` bash
pip install librosa numpy matplotlib scikit-learn joblib
```

## Run the project

1.  Clone or download this repository.
2.  Put the RAVDESS speech actor folders inside `dataset/`.
3.  Install the dependencies.
4.  Run the training and evaluation script:

``` bash
python main.py
```

The script should create the trained model and label encoder files:

-   `emotion_svm_model.pkl`
-   `label_encoder.pkl`

If the script includes a personal test call such as
`predict_emotion("myVoice.wav")`, place that WAV file in the expected
location or change the path to your own audio file.

## Predict an emotion from a WAV file

After training and saving the model, the prediction portion can be used
as follows:

``` python
import joblib
import librosa
import numpy as np

loaded_model = joblib.load("emotion_svm_model.pkl")
loaded_encoder = joblib.load("label_encoder.pkl")

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13
    )
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    return np.concatenate((mfcc_mean, mfcc_std))

def predict_emotion(file_path):
    features = extract_features(file_path).reshape(1, -1)
    prediction = loaded_model.predict(features)
    return loaded_encoder.inverse_transform(prediction)[0]

print(predict_emotion("myVoice.wav"))
```

**Important:** training and inference must use the same sample rate and
the same feature-extraction procedure. The code excerpt used for this
documentation has `sr=None` in the dataset-training loop but `sr=22050`
in inference. Set the training loader to `sr=22050` as well, then
rebuild the features, retrain and resave the model before relying on
this example.

## Project files

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `main.py`                           Dataset processing, feature
                                      extraction, model training,
                                      evaluation and prediction

  `emotion_svm_model.pkl`             Saved trained SVM pipeline

  `label_encoder.pkl`                 Saved mapping between numeric
                                      classes and emotion names

  `dataset/`                          RAVDESS speech actor folders
  -----------------------------------------------------------------------

## Limitations and future improvements

-   RAVDESS recordings are acted performances and may not represent
    natural everyday speech.
-   Performance can vary with recording devices, noise, accents and
    speaking styles.
-   A speaker-independent evaluation should be performed to measure
    generalization to unseen actors.
-   More diverse speech data and careful feature/model experiments may
    improve robustness.
-   A user interface for uploading audio and viewing predictions can
    make the project easier to demonstrate.

## Author

**Your Name**\
Computer Science / AI & ML Student

Update this section with your GitHub profile and project links before
publishing.

## Disclaimer

This project is an educational machine-learning demonstration. Its
output is a predicted dataset emotion category, not a reliable
assessment of a person's actual emotional or mental state.
