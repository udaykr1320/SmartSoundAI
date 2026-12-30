import os
import sqlite3
import tempfile
from datetime import datetime

import numpy as np
import librosa
import joblib

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DATABASE = os.path.join(BASE_DIR, "history.db")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

print("Loading SmartSound AI models...")

try:
    model = joblib.load(
        os.path.join(BASE_DIR, "audio_svm_new.pkl")
    )

    scaler = joblib.load(
        os.path.join(BASE_DIR, "audio_scaler_new.pkl")
    )

    encoder = joblib.load(
        os.path.join(BASE_DIR, "audio_encoder_new.pkl")
    )

    # Check whether SVM supports probability prediction
    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "SVM model does not support predict_proba(). "
            "Train the SVM with probability=True."
        )

    if not hasattr(model, "classes_"):
        raise RuntimeError(
            "Loaded model does not contain trained classes."
        )

    # Check expected feature count
    if hasattr(scaler, "n_features_in_"):
        if scaler.n_features_in_ != 80:
            raise RuntimeError(
                f"Expected 80 features, but scaler expects "
                f"{scaler.n_features_in_}."
            )

    print("All three model files loaded successfully!")

except Exception as error:
    print("MODEL LOADING ERROR:", error)
    raise


# ==========================================
# DATABASE INITIALIZATION
# ==========================================

def initialize_database():

    connection = sqlite3.connect(DATABASE)

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                prediction TEXT,
                confidence REAL,
                created_at TEXT
            )
        """)

        connection.commit()

    finally:
        connection.close()


def save_history(filename, prediction, confidence):

    connection = sqlite3.connect(DATABASE)

    try:
        created_at = datetime.now().strftime(
            "%d-%m-%Y %I:%M %p"
        )

        connection.execute("""
            INSERT INTO history
            (filename, prediction, confidence, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            filename,
            prediction,
            confidence,
            created_at
        ))

        connection.commit()

    finally:
        connection.close()


initialize_database()


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(filepath):

    # Load audio at 22050 Hz
    audio, sr = librosa.load(
        filepath,
        sr=22050,
        mono=True,
        duration=4.0
    )

    if audio.size == 0:
        raise ValueError("Uploaded audio file is empty.")

    # Check for invalid audio values
    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    # Extract 40 MFCC coefficients
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    # Calculate mean and standard deviation
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # Combine features (40 + 40 = 80)
    features = np.concatenate([
        mfcc_mean,
        mfcc_std
    ])

    if features.shape[0] != 80:
        raise ValueError(
            "Incorrect feature dimensions. Expected 80 features."
        )

    return features.reshape(1, -1)


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    return jsonify({
        "status": "ok",
        "message": "SmartSound AI is running"
    })


# ==========================================
# AUDIO PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    if "audio" not in request.files:
        return jsonify({
            "error": "No audio file uploaded."
        }), 400

    file = request.files["audio"]

    if not file or file.filename == "":
        return jsonify({
            "error": "Please select an audio file."
        }), 400

    filename = secure_filename(file.filename)

    if not filename:
        filename = "audio_upload"

    filepath = None

    try:

        # ----------------------------------
        # SAVE TEMPORARY AUDIO FILE
        # ----------------------------------

        suffix = os.path.splitext(filename)[1] or ".wav"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            dir=UPLOAD_FOLDER,
            delete=False
        ) as temp_file:

            filepath = temp_file.name
            file.save(filepath)

        # ----------------------------------
        # EXTRACT AUDIO FEATURES
        # ----------------------------------

        features = extract_features(filepath)

        # ----------------------------------
        # SCALE FEATURES
        # ----------------------------------

        scaled_features = scaler.transform(features)

        # ----------------------------------
        # PREDICT AUDIO CLASS
        # ----------------------------------

        prediction = model.predict(scaled_features)[0]

        # ----------------------------------
        # GET CLASS PROBABILITIES
        # ----------------------------------

        probabilities = model.predict_proba(
            scaled_features
        )[0]

        # ----------------------------------
        # FIND CORRECT PREDICTED CLASS INDEX
        # ----------------------------------

        model_classes = np.asarray(model.classes_)

        matching_indices = np.where(
            model_classes == prediction
        )[0]

        if len(matching_indices) != 1:
            raise RuntimeError(
                "Unable to identify the predicted class index."
            )

        predicted_index = int(matching_indices[0])

        if predicted_index >= len(probabilities):
            raise RuntimeError(
                "Predicted class does not match probability output."
            )

        # ----------------------------------
        # CALCULATE CONFIDENCE
        # ----------------------------------

        confidence = round(
            float(probabilities[predicted_index]) * 100,
            2
        )

        # ----------------------------------
        # DECODE PREDICTED LABEL
        # ----------------------------------

        label = encoder.inverse_transform(
            np.asarray([prediction])
        )[0]

        prediction_name = str(label).replace("_", " ")

        # ----------------------------------
        # SAVE PREDICTION HISTORY
        # ----------------------------------

        save_history(
            filename,
            prediction_name,
            confidence
        )

        # ----------------------------------
        # RETURN RESULT TO FRONTEND
        # ----------------------------------

        return jsonify({
            "success": True,
            "prediction": prediction_name,
            "confidence": confidence,
            "message": "Audio analyzed successfully."
        }), 200

    except Exception as error:

        app.logger.exception(
            "SMARTSOUND AUDIO ANALYSIS ERROR"
        )

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

    finally:

        # ----------------------------------
        # DELETE TEMPORARY AUDIO FILE
        # ----------------------------------

        if filepath and os.path.exists(filepath):

            try:
                os.remove(filepath)

            except OSError:
                app.logger.warning(
                    "Unable to delete temporary file: %s",
                    filepath
                )


# ==========================================
# VIEW PREDICTION HISTORY
# ==========================================

@app.route("/history", methods=["GET"])
def get_history():

    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row

    try:

        rows = connection.execute("""
            SELECT id, filename, prediction, confidence, created_at
            FROM history
            ORDER BY id DESC
        """).fetchall()

        return jsonify([
            dict(row) for row in rows
        ])

    finally:
        connection.close()


# ==========================================
# CLEAR PREDICTION HISTORY
# ==========================================

@app.route("/history", methods=["DELETE"])
def clear_history():

    connection = sqlite3.connect(DATABASE)

    try:

        connection.execute("DELETE FROM history")
        connection.commit()

        return jsonify({
            "success": True,
            "message": "History cleared successfully."
        })

    finally:
        connection.close()


# ==========================================
# HANDLE LARGE FILE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "File is too large. Maximum upload size is 20 MB."
    }), 413


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("--------------------------------------")
    print("SMARTSOUND AI")
    print("Intelligent Audio-Based Safety System")
    print("--------------------------------------")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
