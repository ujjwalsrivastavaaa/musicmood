import os
import joblib
import librosa
import numpy as np
import traceback

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "mood_model.pkl"))
label_encoder = joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl"))

path = r"C:\Users\ujjwa\OneDrive\Desktop\alan.mp3"

try:
    y, sr = librosa.load(path, duration=30)

    features = {
        "chroma_stft": np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
        "rms": np.mean(librosa.feature.rms(y=y)),
        "spectral_centroid": np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        "spectral_bandwidth": np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        "rolloff": np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        "zero_crossing_rate": np.mean(librosa.feature.zero_crossing_rate(y=y)),
    }

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(1, 21):
        features[f"mfcc{i}"] = np.mean(mfcc[i - 1])

    X = np.array(list(features.values()), dtype=np.float32).reshape(1, -1)

    print("Feature shape:", X.shape)
    print("Model expects features like this input count:", X.shape[1])

    pred = model.predict(X)[0]
    mood = label_encoder.inverse_transform([pred])[0]

    print("Predicted mood:", mood)

except Exception as e:
    print("ERROR:", e)
    print(traceback.format_exc())