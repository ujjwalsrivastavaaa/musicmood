import os
import pandas as pd
import librosa
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# FEATURE EXTRACTION FUNCTION
def extract_features(path):
    try:
        y, sr = librosa.load(path, duration=30)

        features = {
            "chroma_stft": np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
            "rms": np.mean(librosa.feature.rms(y=y)),
            "spectral_centroid": np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
            "spectral_bandwidth": np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
            "rolloff": np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
            "zero_crossing_rate": np.mean(librosa.feature.zero_crossing_rate(y)),
        }

        # MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(1, 21):
            features[f"mfcc{i}"] = np.mean(mfcc[i - 1])

        return np.array(list(features.values()))
    except Exception as e:
        print(f"Error extracting features from {path}: {e}")
        return None


# LOAD AND FIX DATASET
df = pd.read_excel(r"D:\java codes\my first project\mood detect\musicmood.xlsx")

# Fix Windows paths
df["path"] = df["path"].apply(lambda x: x.replace("\\", "/"))

X = []
y = []

print("\nExtracting features from audio files...\n")

# Process each row
for index, row in df.iterrows():
    features = extract_features(row["path"])
    if features is not None:
        X.append(features)
        y.append(row["mood"])
    else:
        print(f"Skipping file: {row['path']}")

X = np.array(X)
y = np.array(y)

print("\nFeature extraction complete!")
print(f"Total valid samples: {len(X)}")

# ENCODE MOODS
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# TRAIN MODEL
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y_encoded)

print("\nTraining complete!")

# SAVE MODEL + ENCODER
model_path = os.path.join(BASE_DIR, "mood_model.pkl")
encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

joblib.dump(model, model_path)
joblib.dump(label_encoder, encoder_path)

print("\nSaved mood_model.pkl and label_encoder.pkl successfully!")
print("Model saved at:", model_path)
print("Encoder saved at:", encoder_path)