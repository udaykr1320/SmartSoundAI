
import librosa
import numpy as np
import joblib
from pathlib import Path

# Load new model files
model = joblib.load("audio_svm_new.pkl")
scaler = joblib.load("audio_scaler_new.pkl")
encoder = joblib.load("audio_encoder_new.pkl")

# Select audio file
audio_files = list(Path("Test_Audio").glob("*.wav"))

if not audio_files:
    print("No WAV file found in Test_Audio folder.")
    exit()

audio_path = audio_files[0]

# Extract MFCC features
y, sr = librosa.load(audio_path, sr=22050, duration=4.0)

mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)

features = np.concatenate([
    np.mean(mfcc, axis=1),
    np.std(mfcc, axis=1)
]).reshape(1, -1)

# Scale features
features = scaler.transform(features)

# Predict
prediction = model.predict(features)
label = encoder.inverse_transform(prediction)[0]

probabilities = model.predict_proba(features)[0]
confidence = np.max(probabilities) * 100

print("\nSMARTSOUND AI - AUDIO TEST")
print("--------------------------")
print("Audio file:", audio_path.name)
print("Predicted class:", label)
print("Confidence:", round(confidence, 2), "%")
