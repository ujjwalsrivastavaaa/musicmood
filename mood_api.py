from flask import Flask, request, jsonify
from flask_cors import CORS 
import joblib
import librosa
import numpy as np
import tempfile
import os
import traceback

app = Flask(__name__)
CORS(app) 
@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "ok"})

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("BASE_DIR =", BASE_DIR)

model_path = os.path.join(BASE_DIR, "mood_model.pkl")
encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

print("Loading model from:", model_path)
print("Loading encoder from:", encoder_path)

model = joblib.load(model_path)
label_encoder = joblib.load(encoder_path)


def extract_features(path):
    print("extract_features() path =", path)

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

    arr = np.array(list(features.values()), dtype=np.float32).reshape(1, -1)
    print("Feature shape =", arr.shape)
    return arr


@app.route("/predict", methods=["POST"])
def predict():
    temp_path = None

    print("\n--- /predict called ---")

    try:
        print("request.files keys =", list(request.files.keys()))

        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        uploaded_file = request.files["file"]
        print("Uploaded filename =", uploaded_file.filename)

        suffix = os.path.splitext(uploaded_file.filename)[1]
        if not suffix:
            suffix = ".mp3"

        fd, temp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)

        print("Temp path =", temp_path)

        uploaded_file.save(temp_path)
        print("File saved successfully")

        features = extract_features(temp_path)

        prediction = model.predict(features)[0]
        print("Raw prediction =", prediction)

        mood = label_encoder.inverse_transform([prediction])[0]
        print("Mood =", mood)

        return jsonify({
            "mood": str(mood)
        })

    except Exception as e:
        print("ERROR inside /predict")
        print(traceback.format_exc())
        return jsonify({
            "error": str(e),
            "trace": traceback.format_exc()
        }), 500

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as cleanup_error:
                print("Cleanup error:", cleanup_error)


@app.errorhandler(Exception)
def handle_any_exception(e):
    print("GLOBAL ERROR HANDLER")
    print(traceback.format_exc())
    return jsonify({
        "error": str(e),
        "trace": traceback.format_exc()
    }), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)