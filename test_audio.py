import librosa

path = r"C:\Users\ujjwa\OneDrive\Desktop\alan.mp3"

y, sr = librosa.load(path, duration=30)
print("Loaded OK")
print("Samples:", len(y))
print("Sample rate:", sr)