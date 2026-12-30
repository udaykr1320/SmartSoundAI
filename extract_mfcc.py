
import librosa
import numpy as np
import pandas as pd
from pathlib import Path

# Dataset location
DATASET_PATH = Path("Dataset_New")

features = []
labels = []

# Process each category
for folder in DATASET_PATH.iterdir():

    if not folder.is_dir():
        continue

    label = folder.name
    print(f"\nProcessing: {label}")

    for audio_file in folder.glob("*.wav"):
        try:
            # Load audio
            y, sr = librosa.load(
                audio_file,
                sr=22050,
                duration=4.0
            )

            # Extract 40 MFCC coefficients
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=40
            )

            # Calculate mean and standard deviation
            mfcc_mean = np.mean(mfcc, axis=1)
            mfcc_std = np.std(mfcc, axis=1)

            # Combine features
            feature_vector = np.concatenate(
                [mfcc_mean, mfcc_std]
            )

            features.append(feature_vector)
            labels.append(label)

        except Exception as e:
            print("Error:", audio_file.name, e)

# Create DataFrame
columns = (
    [f"MFCC_Mean_{i}" for i in range(40)] +
    [f"MFCC_Std_{i}" for i in range(40)]
)

df = pd.DataFrame(features, columns=columns)
df["Label"] = labels

# Save features
output_file = DATASET_PATH / "mfcc_features.csv"
df.to_csv(output_file, index=False)

print("\nFeature extraction completed!")
print("Total audio files processed:", len(df))
print("\nClass distribution:")
print(df["Label"].value_counts())
print("\nSaved to:", output_file)
