import tkinter as tk
from tkinter import filedialog
import librosa
import numpy as np
import joblib
import pygame
import pandas as pd
# Load trained model and encoder
model = joblib.load("mood_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

pygame.mixer.init()
current_audio = None

# FEATURE EXTRACTION 
def extract_features(path):
    y, sr = librosa.load(path, duration=30)

    features = {
        "chroma_stft": np.mean(librosa.feature.chroma_stft(y=y, sr=sr)),
        "rms": np.mean(librosa.feature.rms(y=y)),
        "spectral_centroid": np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
        "spectral_bandwidth": np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)),
        "rolloff": np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)),
        "zero_crossing_rate": np.mean(librosa.feature.zero_crossing_rate(y)),
    }

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    for i in range(1, 21):
        features[f"mfcc{i}"] = np.mean(mfcc[i - 1])

    return np.array(list(features.values())).reshape(1, -1)


#  SELECT FILE
def open_file():
    global current_audio

    path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.mp3 *.wav")])
    if not path:
        return

    current_audio = path
    result_label.config(text="Extracting features...")

    try:
        # PREDICT MOOD
        features = extract_features(path)
        pred = model.predict(features)[0]
        mood = label_encoder.inverse_transform([pred])[0]
        result_label.config(text=f"Predicted Mood: {mood}")

        # SAVE PREDICTION BACK TO EXCEL
        try:
            df = pd.read_excel("musicmood.xlsx")
            new_row = {"path": current_audio.replace("\\", "/"), "mood": mood}

            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
            df.to_excel("musicmood.xlsx", index=False)

            print("Saved to Excel:", new_row)

        except Exception as e:
            print("Error saving to Excel:", e)

    except Exception as e:
     
      print("Error:", e)

    pygame.mixer.music.load(path)



#  PLAYER CONTROLS
def play_music():
    if current_audio:
        pygame.mixer.music.play()
        status_label.config(text="Status: Playing")

def pause_music():
    pygame.mixer.music.pause()
    status_label.config(text="Status: Paused")

def resume_music():
    pygame.mixer.music.unpause()
    status_label.config(text="Status: Resumed")

def stop_music():
    pygame.mixer.music.stop()
    status_label.config(text="Status: Stopped")

import random

def open_mood_gui():
    mood_window = tk.Toplevel(root)
    mood_window.title("Play Song by Mood")
    mood_window.geometry("400x250")

    tk.Label(mood_window, text="Enter Mood:", font=("Arial", 14)).pack(pady=10)

    mood_entry = tk.Entry(mood_window, font=("Arial", 14))
    mood_entry.pack(pady=5)

    result_label_mood = tk.Label(mood_window, text="", font=("Arial", 12))
    result_label_mood.pack(pady=10)

    def play_random_song():
        mood = mood_entry.get().strip().lower()

        # Load excel
        try:
            df = pd.read_excel("musicmood.xlsx")
        except:
            result_label_mood.config(text="Error loading Excel file.")
            return

        # Filter songs by mood
        matches = df[df["mood"].str.lower() == mood]

        if matches.empty:
            result_label_mood.config(text="No songs found for this mood.")
            return

        # Pick random song
        song_path = random.choice(matches["path"].tolist())
        result_label_mood.config(text=f"Playing: {song_path}")

        try:
            pygame.mixer.music.load(song_path)
            pygame.mixer.music.play()
        except:
            result_label_mood.config(text="Cannot play file!")

    tk.Button(mood_window, text="Play Random Song",
              font=("Arial", 14), command=play_random_song).pack(pady=20)

root = tk.Tk()
root.title("Music Mood Detector 🎵")
root.geometry("450x400")

tk.Label(root, text="🎵 Music Mood Detection System 🎵",
         font=("Arial", 18, "bold")).pack(pady=10)

tk.Button(root, text="Select Music File",
          font=("Arial", 14),
          command=open_file).pack(pady=10)

result_label = tk.Label(root, text="Prediction will appear here",
                        font=("Arial", 14))
result_label.pack(pady=20)

frame = tk.Frame(root)
frame.pack()

tk.Button(frame, text="▶ Play", font=("Arial", 12), command=play_music).grid(row=0, column=0, padx=5)
tk.Button(frame, text="⏸ Pause", font=("Arial", 12), command=pause_music).grid(row=0, column=1, padx=5)
tk.Button(frame, text="⏯ Resume", font=("Arial", 12), command=resume_music).grid(row=0, column=2, padx=5)
tk.Button(frame, text="⏹ Stop", font=("Arial", 12), command=stop_music).grid(row=0, column=3, padx=5)
tk.Button(root, text="Open Mood Player",font=("Arial", 14), command=open_mood_gui).pack(pady=10)

status_label = tk.Label(root, text="Status: Idle", font=("Arial", 12))
status_label.pack(pady=10)

root.mainloop()