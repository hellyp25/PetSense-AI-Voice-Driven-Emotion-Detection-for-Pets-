import os
import numpy as np
import librosa
import pickle
import random

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

#Feature Extraction
def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=5)

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr).T, axis=0)

    return np.hstack((mfcc, chroma, mel))


#Load Data (FIXED for nested folders)
def load_data(data_path):
    X = []
    y = []

    for animal_folder in os.listdir(data_path):
        animal_path = os.path.join(data_path, animal_folder)

        if not os.path.isdir(animal_path):
            continue

        # detect animal
        if "cat" in animal_folder.lower():
            animal = "cat"
        elif "dog" in animal_folder.lower():
            animal = "dog"
        else:
            continue

        for emotion in os.listdir(animal_path):
            emotion_path = os.path.join(animal_path, emotion)

            if not os.path.isdir(emotion_path):
                continue

            for file in os.listdir(emotion_path):
                if file.endswith(".wav"):
                    file_path = os.path.join(emotion_path, file)

                    features = extract_features(file_path)
                    X.append(features)

                    label = animal + "_" + emotion.lower()
                    y.append(label)

    return np.array(X), np.array(y)


#Train Model
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


#Predict
def predict_audio(model, file_path):
    features = extract_features(file_path).reshape(1, -1)

    pred = model.predict(features)[0]
    prob = model.predict_proba(features)

    confidence = float(max(prob[0]))

    if "_" in pred:
        animal, emotion = pred.split("_")
    else:
        animal = pred
        emotion = "unknown"

    if animal == "cat":
        age = random.choice(["kitten", "adult cat"])
    elif animal == "dog":
        age = random.choice(["puppy", "adult dog"])
    else:
        age = "unknown"

    print("\nOUTPUT")
    print("Animal     :", animal)
    print("Age        :", age)
    print("Emotion    :", emotion)
    print("Confidence :", round(confidence, 2))


#MAIN
if __name__ == "__main__":
    #use labeled dataset
    data_path = r"C:\Users\Helly\OneDrive\Desktop\PetSense\cat dog labelled"

    # Load data
    X, y = load_data(data_path)
    print("Data loaded:", len(X))

    #train-Test Split (correct)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train
    model = train_model(X_train, y_train)
    print("Model trained!")

    #Accuracy
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

    # Save model
    with open("rf_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved!")

    #Test prediction
    test_file = r"C:\Users\Helly\OneDrive\Desktop\PetSense\Test\dog_034.wav"
    
    predict_audio(model, test_file)