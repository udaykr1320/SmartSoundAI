# 🎧 SmartSound AI

### Intelligent Audio-Based Transport Safety Monitoring System

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.10-blue?logo=python](https://img.shields.io/badge/Python-3.10-blue?logo=python)">   \<img src="[https://img.shields.io/badge/Flask-Backend-black?logo=flask](https://img.shields.io/badge/Flask-Backend-black?logo=flask)">   \<img src="[https://img.shields.io/badge/ML-SVM-green](https://img.shields.io/badge/ML-SVM-green)">   \<img src="[https://img.shields.io/badge/Feature%20Extraction-MFCC-purple](https://img.shields.io/badge/Feature%20Extraction-MFCC-purple)"> \</p>

\<p align="center">   \*\*Listen. Analyze. Identify. 🚀\*\* \</p>

---

## 🌟 About the Project

SmartSound AI is an intelligent audio classification web application that analyzes uploaded audio recordings and identifies different sound categories using Machine Learning.

It combines MFCC (Mel-Frequency Cepstral Coefficients) feature extraction with a Support Vector Machine (SVM) classifier to recognize transport-related and environmental sounds.

## 🎯 Sound Categories

| Category            | Description                  |
| ------------------- | ---------------------------- |
| 🚸 Children Playing | Children playing sound proxy |
| 🚨 Emergency Alarm  | Emergency alarm sounds       |
| 🚗 Engine Idling    | Engine idling sound proxy    |
| 📢 Vehicle Horn     | Vehicle horn sounds          |

## ✨ Key Features

- 🎵 Upload audio recordings.
- ▶️ Preview audio before analysis.
- 🤖 Machine learning-based sound classification.
- 📊 Display predicted category and confidence score.
- 📁 Store and view prediction history.
- 📈 Access previous analysis results.

## ⚙️ How It Works

```text
       🎵 Audio Upload
             ↓
      Audio Preprocessing
             ↓
     MFCC Feature Extraction
             ↓
       80 Numerical Features
             ↓
        Feature Scaling
             ↓
      SVM Classification
             ↓
    🎯 Prediction + Confidence
```

## 🧠 Machine Learning Approach

**MFCC – Feature Extraction**

- Extracts 40 MFCC coefficients.
- Calculates mean and standard deviation.
- Produces 80 numerical features per audio recording.

**SVM – Classification**

- Learns patterns from extracted audio features.
- Identifies the most likely sound category.
- Provides a prediction and confidence score.

## 🛠️ Technology Stack

| Component          | Technology             |
| ------------------ | ---------------------- |
| Frontend           | HTML, CSS, JavaScript  |
| Backend            | Python, Flask          |
| Audio Processing   | Librosa, SoundFile     |
| Feature Extraction | MFCC                   |
| ML Algorithm       | Support Vector Machine |
| Data Processing    | NumPy, Pandas          |
| Model Management   | Scikit-learn, Joblib   |
| Database           | SQLite                 |

## 🚀 Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/udaykr1320/SmartSoundAI.git
```

**2. Navigate to the project folder**

```bash
cd SmartSoundAI
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
python app.py
```

**5. Open in your browser**

```text
http://127.0.0.1:5000
```

## 📂 Project Structure

```text
SmartSoundAI/
│
├── app.py
├── requirements.txt
│
├── audio_svm_new.pkl
├── audio_scaler_new.pkl
├── audio_encoder_new.pkl
│
├── train_new_model.py
├── extract_mfcc.py
├── test_new_model.py
│
├── templates/
│   └── index.html
│
└── static/
    ├── script.js
    └── style.css
```

## 👥 Team Members

| Name       | Contribution         |
| ---------- | -------------------- |
| Uday KR    | Frontend Development |
| Pallavi MV | Frontend Development |
| Sinchana A | Backend Development  |
| Shreyas NS | Backend Development  |

## 🔮 Future Enhancements

- Real-time audio monitoring.
- Additional sound categories.
- Improved classification performance.
- Mobile application integration.
- Real-world transport safety deployment.

## 🎯 Project Objective

To develop an intelligent audio classification system that recognizes different sound categories and provides useful insights through a user-friendly web application.

---

\<p align="center">
&#x20; ⭐ If you find this project interesting, consider starring this repository!
\</p>

\<p align="center">
&#x20; \*\*SmartSound AI – Making Audio Intelligence Smarter! 🚀\*\*
\</p>

\<p align="center">
&#x20; \<a href="[https://github.com/udaykr1320/SmartSoundAI](https://github.com/udaykr1320/SmartSoundAI)">View Project on GitHub\</a>
\</p>
