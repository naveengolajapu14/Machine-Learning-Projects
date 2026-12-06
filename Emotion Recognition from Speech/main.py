# '''
#     MFCC = Mel-Frequency Cepstral Coefficients.

# An audio recording contains a waveform. But feeding raw audio directly into a traditional ML model isn't straightforward.

# MFCC helps represent important characteristics of the sound as numerical features.
# '''

# Code	Emotion
# 01	Neutral
# 02	Calm
# 03	Happy
# 04	Sad
# 05	Angry
# 06	Fearful
# 07	Disgust
# 08	Surprised

import os

#It helps Python interact with files and directories.

import librosa

# Librosa is a Python library used for audio analysis and processing.
# In our project, we'll use it to:
# - Load audio files.
# - Extract audio features.
# - Convert speech into numerical representations.
# - Calculate MFCCs (Mel-Frequency Cepstral Coefficients).

import matplotlib.pyplot as plt
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,classification_report,
                             confusion_matrix,ConfusionMatrixDisplay)
# Import SVC (Support Vector Classifier) to classify audio emotions
from sklearn.svm import SVC
# Import make_pipeline to combine feature scaling and model training
from sklearn.pipeline import make_pipeline,Pipeline
# Import StandardScaler to bring all MFCC features to a comparable scale(Mean=0,SD=1)
from sklearn.preprocessing import StandardScaler
#GridSearchCV tests different parameter combinations using cross-validation on the training data.
from sklearn.model_selection import GridSearchCV

from sklearn.decomposition import PCA

DATASET_PATH="dataset"

for actor_folder in os.listdir(DATASET_PATH):
    actor_path=os.path.join(DATASET_PATH,actor_folder)
    if os.path.isdir(actor_path):
        files=os.listdir(actor_path)
        print(actor_folder,":",len(files),"audio files")    

# os.listdir() lists files and folders.
# os.path.join() constructs the folder path.
# os.path.isdir() checks whether an item is a directory.
# len(files) counts the audio files.         

#================3-Extract Emotion Labels==============
print()

filename = "03-01-05-01-02-02-12.wav"
#Basically the audio file name looks like above the 3rd value is emotion code.
parts=filename.split("-")
emotion_code=parts[2]

print(f"Emotion code: {emotion_code}")

#======convert Emotion Code to Emotion========
print()

emotion_mapping={
     "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

emotion=emotion_mapping[emotion_code]

print(emotion)

# .wav file stores audio as a sequence of numerical measurements called audio samples.
# Think of a microphone recording your voice.
# It captures changes in sound pressure over time and represents them digitally.
# We'll use Librosa to load and inspect these recordings.

audio_file=os.path.join(
    DATASET_PATH,
    "Actor_01",
    "03-01-05-01-02-02-01.wav"
)
audio,sample_rate=librosa.load(
    audio_file,
    sr=None
)

# What is a sample?
# Imagine someone speaking.
# A microphone captures sound waves and converts them into digital numerical measurements.
# Each individual measurement is called a sample.

print("Audio Shape: ",audio.shape)#audio contains the numerical audio samples.
print("Sampling rate: ",sample_rate)#sample_rate tells us how many audio samples are captured per second.
print("Duration: ",len(audio)/sample_rate,"seconds")

#==============Vizualizing the wave form============

plt.figure(figsize=(12,4))

librosa.display.waveshow(
    audio,
    sr=sample_rate
)

plt.title("Speech Audio Waveform")
plt.xlabel("Time(seconds)")
#What is amplitude?
# Amplitude represents the strength or magnitude of a sound wave at a particular moment.
# In simple terms, it tells us how far the sound wave moves from its zero (middle) position.
#Larger amplitude: Stronger signal.
#Smaller amplitude: Weaker signal.
plt.ylabel("Amplitude")

plt.show()

# '''1. Why do we need MFCC(Mel-Frequency Cepstral Coefficients.)?
# Remember, our audio variable contains thousands of numerical samples.

# But our ML model needs useful representations
# of the audio to learn patterns associated with emotions.

# For example, different emotional expressions can have different:
# - Pitch characteristics
# - Voice quality
# - Spectral characteristics
# - Energy patterns
# MFCC helps capture aspects of the spectral characteristics of speech.'''

# Feature Extractor: Raw Audio signal-> MFCC Extraction(Converts audio into useful spectral features) ->
                   #-> Numerical feature Representation(A collection of coeff values)->
                   # -> ML classification Model
#MFCC converts speech audio into a set of numerical features that represent its short-term spectral characteristics.

mfcc=librosa.feature.mfcc(
    y=audio,#audio	Audio signal: contains the actual audio samples.
    sr=sample_rate,#	Sampling rate contains the number of samples per second.
    
    n_mfcc=13#13 coeff from per frame
)

print("MFCC Shape: ",mfcc.shape)
#Op/- MFCC shape: (13, 351)(13 mfcc coeff, and 200 time frames )
#Time Freame:-
#->Audio is divided into small overlapping segments. MFCC features are calculated for each segment.

#============Visulaization of MFCC=============

plt.figure(figsize=(12,5))

librosa.display.specshow(
    mfcc,
    sr=sample_rate,
    x_axis="time"
)

plt.colorbar(format="%+2.0f")
plt.title("Sample MFCC Visulization")
plt.tight_layout()
plt.show()


'''
1. What does the heatmap represent?
The MFCC heatmap represents how the 13 MFCC coefficient values change throughout the audio recording.

Remember our MFCC output:
mfcc.shape = (13, 150)

It contains 13 coefficients calculated across 150 time frames.

The heatmap converts these numerical values into colours so that we can visually understand their variations.

Read it like this:
- X-axis: Time (how the speech progresses).
- Y-axis: MFCC coefficients (0 to 12).
- Colours: Numerical values of those coefficients.
For example, if a particular coefficient changes significantly during speech, its colour will change across the corresponding time frames.
2. Why is it useful for our project?
Imagine two recordings:
- Recording A: A person speaking calmly.
- Recording B: A person speaking angrily.
Their voices may have different spectral characteristics.

MFCC captures some of those differences as numerical values.

The heatmap helps us visually inspect those changes.


The patterns might differ, but remember: we cannot reliably identify an emotion just by looking at a heatmap.

Our ML model learns statistical patterns from many labelled recordings.
3. How does this help the ML model?
This is the important connection:
Audio recording

MFCC extraction

Numerical coefficient matrix

Feature processing

ML model learns patterns
Emotion prediction

The ML model uses the numerical MFCC features, not the colours in the heatmap.

The heatmap is primarily for our visualization and analysis.
4. Remember these three things
1. MFCC extracts useful spectral characteristics from audio.
2. Heatmaps visualize how MFCC coefficients vary over time.
3. The ML model learns relationships between these features and emotion labels.
    '''

'''
    The recordings have different durations, resulting in different numbers of time frames.

The problem: Traditional ML algorithms such as Random Forest and SVM expect every training sample to have the same number of features.

We need a way to convert these variable-sized MFCC matrices into fixed-sized vectors.'''

#The solution is finding the mean of the 13 frames and stores into a vectors

mfcc_mean=np.mean(mfcc,axis=1)

# Regardless of whether an audio recording has 100 or 200 time frames,
# its mean feature vector will contain 13 values.

'''Why axis=1?

Our MFCC matrix has shape (13, time_frames).
- axis=1 calculates the mean across time frames.
- We get one mean value for each of the 13 coefficients.'''

# Extract features for all Recordings: 

print()
'''
    X → MFCC features.
    y → Emotion labels.'''

x=[]
y=[]

for actor_folder in os.listdir(DATASET_PATH):
    actor_path=os.path.join(DATASET_PATH,actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for filename in os.listdir(actor_path):
        if filename.endswith(".wav"):
            file_path=os.path.join(actor_path,filename)#making - dataset/Actor_01/audio1.wav

            parts=filename.split("-")
            emotion_code=parts[2]
            audio,sample_rate=librosa.load(
                file_path,
                sr=None
            )
            mfcc=librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=13
            )
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)

            #Add more MFCC information
            #Delta MFCC features.
            # Delta features capture how MFCC values change over time. 
            #Librosa estimates the rate of change around each frame using neighboring frames.
            # This can give us additional information about speech dynamics.

            # mfcc_delta=librosa.feature.delta(mfcc) # creates same size array of those approx chage values
            # delta_mean=np.mean(mfcc_delta,axis=1) 
            # delta_sd=np.std(mfcc,axis=1)

            mfcc_features = np.concatenate((mfcc_mean, mfcc_std))
            x.append(mfcc_features)
            y.append(emotion_mapping[emotion_code])
x=np.array(x)
y=np.array(y)
'''
X.shape = (1440, 13) → 1,440 recordings, each with 13 MFCC features.
y.shape = (1440,) → 1,440 emotion labels.
'''
print("Feature dataset shape:", x.shape) # (1440, 13) -> 1440 = Number of audio recordings.  #13 = MFCC features extracted from each recording.
print("Label dataset shape:", y.shape) # (1440,) y stores the emotion labels corresponding to each audio recording.
                                        #Our dataset contains 1,440 recordings, so we have 1,440 corresponding labels.
print("Total audio files:", len(x))

#how many audio recordings belong to each emotion

unique_emotion,counts=np.unique(y,return_counts=True)
for emotion,count in zip(unique_emotion,counts):    #zip() combines corresponding elements from multiple iterables.
    print(f"{emotion}: {count}")

#Split the dataset

'''An ensemble is a machine learning approach
where we combine multiple models to make a prediction.

Random Forest is an ensemble machine learning algorithm 
that combines multiple decision trees.
'''

X_train,X_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training Datashape: {X_train.shape}")
print(f"Test Datashape: {X_test.shape}")
print(f"Labels: {y_train.shape}")
print(f"Test Label: {y_test.shape}")

'''Training labels
happy, sad, angry
        |
LabelEncoder.fit_transform()
Learns mapping + converts labels
        |
Numerical training labels
        [1, 2, 0]
        |
Testing labels
sad, happy, angry
        |
LabelEncoder.transform()
Reuses the learned mapping
        |
Numerical testing labels
        [2, 1, 0]
        '''

encoder=LabelEncoder()


'''
    fit_transform(): learns the emotion-to-number mapping from training labels and converts them.
    transform() : applies that same mapping to test labels.
'''

y_train=encoder.fit_transform(y_train)# To make classes for each emotion type
y_test=encoder.transform(y_test)#Transforming only code already made class avove fit_transform

print(f"Emotion classes: {encoder.classes_}")
print("Encoded classes: ",y_train[:10])



# Random Forest?

# Imagine asking 100 people to identify the emotion in an audio recording.
# - One person predicts Angry.
# - Another predicts Happy.
# - Another predicts Angry.
# If most people vote Angry, we choose Angry.

# Random Forest works with a similar idea, except it uses multiple Decision Trees. 
# Each tree makes a prediction, and the forest combines their votes.

model=RandomForestClassifier(
    n_estimators=300,#100 decision trees
    max_depth=20,
    min_samples_split=4,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train,y_train)
print("Model Trained Successfully")

y_pred=model.predict(X_test)

for pred,act in zip(y_pred[:10],y_test[:10]):
    print(f"Predicted: {pred}| Actual:{act}")

print("Accuracy: ",accuracy_score(y_test,y_pred)*100)    
print()


print("Classification Report of RF: ")

print(classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_
))

'''
    1. Precision
        When the model predicts an emotion, how often is it correct?
    2. Recall
        Out of all recordings that actually belong to an emotion, how many did the model identify correctly?
    3. F1-score
        F1-score combines Precision and Recall into one metric.
    4. What are macro avg and weighted avg?
        - Macro average (0.56): Calculates the average metric across all eight emotions, giving each emotion equal importance.
        - Weighted average (0.57): Calculates the average while considering how many recordings each emotion has.

        '''

# Improving the model

'''We currently extract only the mean of 13 MFCC coefficients.

But we can extract additional information: standard deviation.

Why?
    The mean tells us the average MFCC value, 
    while standard deviation tells us how much those values vary throughout the recording.'''

# Using Support Vector Classifier training the Dataset

# Create an SVM pipeline with two steps:
# 1. StandardScaler: Standardizes features using training data statistics
    # First, StandardScaler standardizes the MFCC features so that features
    # with different numerical ranges become comparable.
    # It calculates the mean and standard deviation from X_train and uses
    # those values to transform the training features.
# 2. SVC: Learns patterns and classifies emotions using the scaled features
    # SVC (Support Vector Classifier) receives the scaled features
    # and learns patterns that help distinguish different emotions.
    # During prediction, the same scaler automatically transforms X_test
    # before SVC predicts the emotions.
'''SVM uses distances between data points when determining its decision boundary.
    Imagine one feature has values around 300 and another has values around 0.5.
    The feature with larger numerical values can have a much stronger influence on those distances.
    We don't want the difference in numerical scale to dominate the learning process.
    That's why we use StandardScaler.
    '''    

'''
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
fit() — Learn the statistics

StandardScaler calculates the mean and standard deviation of each column.

For our example:
Feature	Mean	Standard deviation
MFCC 1	200	81.65
MFCC 2	20	8.16
MFCC 3	1.0	0.41

It calculates these separately for each feature (column), not for the entire dataset.

B. transform() — Change the values

It uses the calculated mean and standard deviation to standardize every value.

The formula is:

z = (x-mean)/SD

'''
#SVM tries to find a decision boundary to separate different emotion classes.
svm_model=make_pipeline(
    StandardScaler(),
    
    SVC(kernel="rbf",C=10,gamma="scale")

    #-->Kernel="rbf"-->

    # But sometimes the data cannot be separated using a simple straight line.

    # A straight-line boundary might not separate these classes properly for the data scattered like in closed or jumbled like shape.

    # That's where the RBF kernel helps.
    # - RBF stands for Radial Basis Function.
    # - It allows SVM to create curved, non-linear decision boundaries.
    # - It helps separate more complex data patterns.
    # In our project, emotions may have complex patterns in MFCC feature space, so RBF is a useful starting choice.

    #-->C=10

    # This controls how strongly SVM tries to avoid classification errors on the training data.
    # Imagine two situations:

    # - A smaller C allows some training mistakes in exchange for a wider margin.
    # - A larger C penalizes training mistakes more strongly and tries harder to classify training samples correctly.


    #-->gamma="scale"  : 
        # This parameter controls how far the influence of an individual training sample reaches when using the RBF kernel.

        # Imagine one training sample representing a Happy audio recording.
        # - Smaller gamma → Its influence reaches farther.
        # - Larger gamma → Its influence is more localized around that sample.

        # What does "scale" mean?
        
        # Scikit-learn automatically calculates gamma using:
        
        # γ=i/(n-features*X.var())
         
        # Where:
        
        # n_features = Number of input features.
        
        # X.var() = Variance of the input features.
        
        # Because we're using StandardScaler, this calculation happens using the scaled training features.
        
        # You don't need to manually calculate gamma when using "scale".
)

svm_model.fit(X_train,y_train)

print("SVM Trained Successfully")

svm_pred=svm_model.predict(X_test)

print("SVM Accuracy: ",accuracy_score(y_test,svm_pred)*100)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Random Forest confusion matrix
cm_rf = confusion_matrix(y_test, y_pred)

disp_rf = ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=encoder.classes_
)

disp_rf.plot(
    ax=axes[0],
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

axes[0].set_title("Random Forest")

# SVM confusion matrix
cm_svm = confusion_matrix(y_test, svm_pred)

disp_svm = ConfusionMatrixDisplay(
    confusion_matrix=cm_svm,
    display_labels=encoder.classes_
)

disp_svm.plot(
    ax=axes[1],
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

axes[1].set_title("SVM")

plt.tight_layout()
plt.show()

print("SVM Accuracy: ",accuracy_score(y_test,svm_pred)*100)
print()
print("Classification report of Original SVM: ",classification_report(
    y_test,
    svm_pred,
    target_names=encoder.classes_
))

# Improving further more. Among multiple parameter combinations of C or gamma.

param_grid={
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": ["scale", 0.01, 0.001],
    "svc__kernel": ["rbf"],
    "svc__class_weight":[None,"balanced"]
    #None: Treats all classes equally.
    #"balanced": Automatically gives more weight to classes with fewer training samples.like neutral
}

'''
Grid → Different combinations of parameter values.
Search → Tests those combinations.
CV → Cross-validation.'''
grid_search=GridSearchCV(
    svm_model,
    param_grid,
    cv=5,
    scoring="f1_macro",
    n_jobs=-1#This controls how many CPU processing jobs can run in parallel.

    # GridSearchCV automatically searches for the best SVM hyperparameter combination.
    # svm_model: The SVM pipeline containing StandardScaler and SVC.
    # param_grid: Contains different C, gamma and kernel values to experiment with.
    # cv=5: Divides training data into 5 folds and performs 5 rounds of cross-validation.
    # Each round uses 4 folds for training and 1 fold for validation.
    # scoring="f1_macro": Evaluates performance by calculating the F1-score
    # for each emotion class and taking their unweighted average.
    # n_jobs=-1: Uses all available CPU processing jobs to speed up the search.
)

grid_search.fit(X_train,y_train)
print("SVM Trained Successfully with multiple combinations")

print("Best parameters: ",grid_search.best_params_)
print("Best CV F1-score: ",grid_search.best_score_)


#Found Best SVM 

best_svm=grid_search.best_estimator_
tuned_pred=best_svm.predict(X_test)

print("Tune SVM Accuracy: ",accuracy_score(y_test,tuned_pred)*100)
print()
print("Best SVM Classification Report: ",classification_report(
    y_test,
    tuned_pred,
    target_names=encoder.classes_
))


# Improving using another concept

 #PCA (Principal Component Analysis): PCA is a dimensionality reduction technique.
    # PCA reduces the number of features in a dataset while trying to preserve as much important information (variation) as possible.
#the idea.

# We currently give the SVM 26 features per audio recording:
# - 13 MFCC mean values
# - 13 MFCC standard deviation values
# PCA tries to compress these 26 features into fewer new features while retaining as much variation in the data as possible.

# PCA creates principal components by analyzing the entire training dataset, not one recording at a time.

#More variance doesn't necessarily mean more useful information for emotion prediction.
pca_svm=Pipeline([
    ("scaler",StandardScaler()),#standardizes your features.
    ("pca",PCA(n_components=0.99)),#retains enough components to explain 95% variance.
                #-> Keep enough principal components so that they collectively preserve at least 95% of the total variance in the original dataset.(how closed/far together)
    ("svc",SVC(kernel="rbf",C=100,gamma="scale")) #trains the classification model using the reduced features.
])
pca_svm.fit(X_train,y_train)
print("PCA trained successfully")

print()

pca_pred=pca_svm.predict(X_test)

print("PCA SVM Accuracy: ",accuracy_score(y_test,pca_pred)*100)


fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Tuned SVM confusion matrix
cm_svm = confusion_matrix(y_test, tuned_pred)

disp_svm = ConfusionMatrixDisplay(
    confusion_matrix=cm_svm,
    display_labels=encoder.classes_
)

disp_svm.plot(
    ax=axes[0],
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

axes[0].set_title("Tuned SVM")

# PCASVM confusion matrix
cm_pca = confusion_matrix(y_test, pca_pred)

disp_pca = ConfusionMatrixDisplay(
    confusion_matrix=cm_pca,
    display_labels=encoder.classes_
)

disp_pca.plot(
    ax=axes[1],
    cmap="Blues",
    xticks_rotation=45,
    colorbar=False
)

axes[1].set_title("PCA SVM")

plt.tight_layout()
plt.show()

print("CLassification Report of PCA SVM: ",
      classification_report(
          y_test,
          pca_pred,
          target_names=encoder.classes_
      ))

'''
    What did we learn?
PCA reduced the feature dimensions, but performance also dropped.

This tells us that some information removed during dimensionality
reduction may have been useful for distinguishing emotions.

One important detail: PCA retaining 95% variance doesn't mean it retains 95% of the emotion-related information.
'''


'''
    Finallly Experiment results so far:

        Experiment	                    Accuracy
        Random Forest (26 features)	    60.07%
        SVM (26 features)	            68.75%
        Tuned SVM (26 features)	        70.49%
        SVM + PCA (95%)	                65.97%
        SVM + Delta MFCC (52 features)	59.03%

    Our original 26 MFCC features contain useful information.
    PCA dimensionality reduction didn't improve performance.
    More features don't necessarily mean better performance.
    Tuned SVM is currently our best model.
'''

#PCA analysis

pca=pca_svm.named_steps["pca"]

print("Original Features: ",X_train.shape[1])
print("Features Retained: ",pca.n_components_)

print("Explained Variance: ",sum(pca.explained_variance_ratio_))

#This will show how much variance PC1, PC2, PC3, and the remaining components individually explain.-->
print("Each Princle compoonent Analysis:")
print(pca.explained_variance_ratio_)

'''#Cummulative Frequency :
        ex: PC1 = 34.52%
            PC1 + PC2 = 43.15%
            PC1 + PC2 + PC3 = 51.29%
    '''
cum_var=np.cumsum(pca.explained_variance_ratio_)
print("Cummulative Variance: ",cum_var)

#Plot cumulative explained variance

plt.figure(figsize=(9,5))

plt.plot(
    range(1,len(cum_var)+1),
    cum_var,
    marker='o'
)
plt.axhline(y=0.95,linestyle="--",label="95% Variance")
plt.xlabel("Number of Principle components")
plt.ylabel("Cummulative Explained Variance")
plt.title("PCA - Cumulative Explained Variance")
plt.legend()
plt.grid()
plt.show()


# Final Model Evaluation:

from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ConfusionMatrixDisplay.from_predictions(
    y_test,
    tuned_pred,
    display_labels=encoder.classes_,
    xticks_rotation=45,
    cmap="Blues"
)

plt.title("Tuned SVM Confusion Matrix")
plt.tight_layout()
plt.show()

# Model Saving

import joblib

joblib.dump(best_svm,"emotion_svm_model.pkl") #Stores the trained SVM pipeline, including its scaler
joblib.dump(encoder,"label_encoder.pkl")       #Converts predicted numeric labels back into emotion names  
print("Model and encoder saved successfully!")

loaded_model=joblib.load("emotion_svm_model.pkl")
loaded_encoder=joblib.load("label_encoder.pkl")

print("Model loaded successfully")


def extract_features(file_path):
    audio,sample_rate=librosa.load(
        file_path,
        sr=22050
    )
    mfcc=librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=13
    )

    mfcc_mean=np.mean(mfcc,axis=1)
    mfcc_std=np.std(mfcc,axis=1)

    mfcc_features=np.concatenate(
        (mfcc_mean,
        mfcc_std)
    )
    return mfcc_features

def predict_emotion(file_path):
    features = extract_features(file_path)
    features=features.reshape(1,-1)
    prediction = loaded_model.predict(features)
    emotion = loaded_encoder.inverse_transform(prediction)
    return emotion[0]

'''reshape(1, -1) converts our 26 values into a two-dimensional array with one recording.
loaded_model.predict() predicts the encoded emotion.
inverse_transform() converts the encoded number back into its emotion name.'''

#predicting file Out source

result=predict_emotion("testVoice.wav")
print("Predicted Emotion: ",result)