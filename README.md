# SmartAttend-AI

An AI-powered attendance management and adaptive study planning system integrating Computer Vision, Machine Learning, and full-stack web development.

## Project Overview

SmartAttend-AI is an academic project designed to automate classroom attendance, analyse student performance, identify attendance risks, and support personalised academic planning.

## Key Features

- Real-time multi-face detection and recognition
- Student registration and facial embedding generation
- Liveness detection and anti-spoofing
- Automatic attendance marking
- Duplicate attendance prevention
- Subject-wise attendance management
- Attendance analytics dashboard
- Attendance risk prediction
- What-if attendance simulation
- Academic performance prediction
- Adaptive study planning
- Student behaviour analysis

## Machine Learning and Computer Vision

| Technology | Application |
|---|---|
| YuNet | Face detection |
| SFace | Face recognition |
| Logistic Regression | Attendance prediction |
| Gradient Descent | Model optimisation |
| Decision Tree | Classification |
| Random Forest | Academic performance prediction |
| K-Means Clustering | Student behaviour analysis |

## Technology Stack

- **Frontend:** HTML, CSS, JavaScript, Bootstrap, Chart.js
- **Backend:** Python, Flask, SQLAlchemy
- **Database:** MySQL
- **Computer Vision:** OpenCV, ONNX
- **Machine Learning:** NumPy, Scikit-learn
- **Version Control:** Git and GitHub

## Project Structure

```text
SmartAttend-AI/
├── backend/
├── frontend/
├── cv_ml/
├── database/
├── scripts/
├── requirements.txt
├── .env.example
├── .gitignore
├── run.py
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Akanksh31/SmartAttend-AI.git
cd SmartAttend-AI
```

### 2. Create a virtual environment

```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```cmd
pip install -r requirements.txt
pip install -e .
```

### 4. Configure environment variables

```cmd
copy .env.example .env
notepad .env
```

Configure your local MySQL credentials and a unique Flask secret key.

### 5. Initialise the database

```cmd
python scripts/init_db.py
```

### 6. Run the application

```cmd
python run.py
```

Open http://127.0.0.1:5000 in your browser.

## Privacy and Responsible AI

- Attendance benchmark data is synthetically generated for academic demonstration.
- Sample student registration records are fictitious.
- Real student photographs, facial embeddings and private credentials should not be committed to the repository.
- Biometric data must be collected and processed with appropriate consent and security safeguards.
- Predictions are intended for educational demonstration and are not validated for consequential academic decisions.

## Dataset Attribution

The academic performance prediction module uses the Student Performance Dataset from the UCI Machine Learning Repository.

- **Author:** Paulo Cortez (2008)
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Source:** https://doi.org/10.24432/C5TG7T

## Third-Party Models and Acknowledgements

- **YuNet:** OpenCV Zoo face detection model (MIT License).
- **SFace:** OpenCV Zoo face recognition model (Apache License 2.0).

Source: https://github.com/opencv/opencv_zoo

The respective model licenses are included in `cv_ml/face_detector/models/`.

## Project Purpose

Developed as an undergraduate engineering project demonstrating the practical integration of artificial intelligence, computer vision, machine learning, database management and full-stack web development.

## Disclaimer

This project is intended for academic and educational purposes. Further security, privacy, accuracy and reliability testing is required before real-world deployment.