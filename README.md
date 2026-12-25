# Smart Multi-Face Attendance & Attendance Prediction
### Using Computer Vision and Machine Learning

A college project that automates classroom attendance using real-time
multi-face recognition, anti-spoofing, and ML-based attendance prediction —
all backed by a MySQL database and served through a web dashboard.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Feature List](#2-feature-list)
3. [Tech Stack](#3-tech-stack)
4. [Project Structure](#4-project-structure)
5. [Module Map](#5-module-map)
6. [Database Schema](#6-database-schema)
7. [CV/ML Pipeline](#7-cvml-pipeline)
8. [ML Prediction & Gradient Descent](#8-ml-prediction--gradient-descent)
9. [Getting Started](#9-getting-started)
10. [Development Workflow](#10-development-workflow)
11. [API Reference](#11-api-reference)
12. [Environment Variables](#12-environment-variables)

---

## 1. Project Overview

Traditional manual attendance is slow, error-prone, and easy to fake.
This system replaces it with:

- A **camera feed** that detects and identifies multiple faces simultaneously
- **Liveness detection** that blocks photo/video spoofing attacks
- **Automatic duplicate prevention** so the same student cannot be marked twice per slot
- A **web dashboard** for real-time monitoring, analytics, and prediction
- An **ML model** (Logistic Regression + custom Gradient Descent) that predicts
  whether a student is at risk of falling below the 75 % attendance threshold

The project is built module by module so each feature can be tested
independently before integrating with the next.

---

## 2. Feature List

| # | Feature | Status |
|---|---------|--------|
| 1 | Student registration (form + photo) | 🔲 Module 1 |
| 2 | Face image capture & embedding generation | 🔲 Module 2 |
| 3 | Multi-face recognition in live video | 🔲 Module 3 |
| 4 | Anti-spoofing / liveness detection | 🔲 Module 4 |
| 5 | Automatic attendance marking | 🔲 Module 5 |
| 6 | Multiple subjects support | 🔲 Module 6 |
| 7 | Duplicate attendance prevention | 🔲 Module 7 |
| 8 | Attendance analytics dashboard | 🔲 Module 8 |
| 9 | ML-based attendance prediction | 🔲 Module 9 |
| 10 | Attendance risk prediction (low/medium/high) | 🔲 Module 10 |
| 11 | Attendance trend prediction | 🔲 Module 11 |
| 12 | Subject-wise attendance prediction | 🔲 Module 12 |
| 13 | What-if attendance simulation | 🔲 Module 13 |
| 14 | Gradient Descent optimiser (calculus component) | 🔲 Module 9 |
| 15 | MySQL database | ✅ Done |
| 16 | Web dashboard (Flask + Bootstrap 5) | 🔲 Module 1+ |

🔲 = scaffolded, ready to implement &nbsp;|&nbsp; ✅ = complete

---

## 3. Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11 · Flask 3 · Flask-SQLAlchemy |
| Database | MySQL 8 · PyMySQL |
| Computer Vision | OpenCV · MTCNN / RetinaFace (Module 2) |
| Face Embeddings | FaceNet / ArcFace (Module 2) |
| Liveness Detection | MiniFASNet ONNX (Module 4) |
| ML / Optimisation | NumPy · Custom Gradient Descent (Module 9) |
| Frontend | Bootstrap 5 · Chart.js · Vanilla JS |
| Testing | pytest · pytest-flask |
| Dev Tools | python-dotenv · flask-cors |

---

## 4. Project Structure

```
smart attendance/
│
├── backend/                        # Flask application
│   ├── app/
│   │   ├── __init__.py             # App factory (create_app)
│   │   ├── config/
│   │   │   ├── settings.py         # Config classes (Dev / Prod / Test)
│   │   │   └── database.py         # SQLAlchemy init
│   │   ├── models/                 # ORM models
│   │   │   ├── student.py
│   │   │   ├── subject.py
│   │   │   ├── attendance_record.py
│   │   │   └── prediction.py
│   │   ├── modules/                # Business logic (one folder per feature)
│   │   │   ├── registration/       # Module 1
│   │   │   ├── face_recognition/   # Modules 2 & 3
│   │   │   ├── anti_spoofing/      # Module 4
│   │   │   ├── attendance/         # Modules 5–7
│   │   │   ├── analytics/          # Module 8
│   │   │   └── prediction/         # Modules 9–13
│   │   ├── routes/                 # Flask blueprints
│   │   │   ├── page_routes.py      # HTML page rendering
│   │   │   ├── registration_routes.py
│   │   │   ├── attendance_routes.py
│   │   │   ├── analytics_routes.py
│   │   │   └── prediction_routes.py
│   │   └── utils/
│   │       ├── response.py         # Standardised JSON helpers
│   │       ├── validators.py       # Input validation
│   │       └── logger.py           # Rotating file + console logger
│   ├── tests/
│   │   └── test_placeholder.py
│   └── conftest.py                 # pytest fixtures
│
├── frontend/
│   ├── templates/
│   │   ├── base.html               # Sidebar + topbar layout
│   │   ├── pages/                  # One HTML file per page
│   │   │   ├── dashboard.html
│   │   │   ├── registration.html
│   │   │   ├── attendance.html
│   │   │   ├── analytics.html
│   │   │   ├── prediction.html
│   │   │   ├── students.html
│   │   │   └── subjects.html
│   │   └── components/             # Reusable HTML snippets
│   │       ├── spinner.html
│   │       └── alert.html
│   └── static/
│       ├── css/main.css            # Global styles
│       └── js/
│           ├── main.js             # API helper, toast, sidebar toggle
│           ├── dashboard.js
│           ├── registration.js     # Camera capture logic
│           ├── attendance.js       # Live session management
│           ├── analytics.js        # Chart rendering
│           ├── prediction.js       # ML result display
│           ├── students.js
│           └── subjects.js
│
├── cv_ml/                          # Computer Vision & ML pipeline
│   ├── face_detector/
│   │   ├── detector.py             # FaceDetector + FaceDetection dataclass
│   │   └── aligner.py              # Face alignment / crop
│   ├── embeddings/
│   │   ├── extractor.py            # EmbeddingExtractor (FaceNet / ArcFace)
│   │   ├── store.py                # EmbeddingStore (disk + in-memory cache)
│   │   └── data/                   # <student_id>.npy files (gitignored)
│   ├── liveness/
│   │   ├── liveness_detector.py    # Texture + CNN fusion detector
│   │   └── models/                 # ONNX weights (gitignored)
│   ├── prediction_models/
│   │   ├── gradient_descent.py     # Custom BGD / SGD / MBGD optimiser ★
│   │   ├── attendance_predictor.py # Full Logistic Regression pipeline
│   │   ├── feature_engineering.py  # 5 features from attendance history
│   │   ├── model_evaluator.py      # Accuracy, F1, ROC-AUC, confusion matrix
│   │   ├── train_model.py          # CLI training script
│   │   └── saved_models/           # .npz weights (gitignored)
│   └── training_data/
│       ├── raw/                    # Original face images (gitignored)
│       └── processed/              # Aligned crops (gitignored)
│
├── database/
│   ├── schema.sql                  # Full schema (run once)
│   ├── migrations/
│   │   ├── 001_initial_schema.sql
│   │   ├── 002_add_student_subjects.sql
│   │   └── 003_add_audit_log.sql
│   └── seeds/
│       ├── 01_subjects.sql         # 7 sample subjects
│       ├── 02_students.sql         # 10 sample students
│       ├── 03_enrolments.sql       # Enrols students in subjects
│       └── 04_sample_attendance.sql # Realistic attendance history
│
├── scripts/
│   ├── init_db.py                  # One-shot DB setup
│   ├── migrate.py                  # Migration runner (up / status)
│   ├── seed_db.py                  # Seed file runner
│   └── generate_seed_data.py       # Synthetic data generator
│
├── uploads/student_photos/         # Registered photos (gitignored)
├── logs/                           # Runtime logs (gitignored)
│
├── run.py                          # Dev server entry point
├── wsgi.py                         # Production WSGI entry point
├── requirements.txt
├── setup.py
├── pytest.ini
├── .env.example                    # Environment variable template
├── .env                            # Your local secrets (gitignored)
└── .gitignore
```

---

## 5. Module Map

Each module is self-contained: implement it, test it, then move to the next.

```
Module 1 — Student Registration
  backend/app/modules/registration/service.py
  backend/app/routes/registration_routes.py
  frontend/templates/pages/registration.html
  frontend/static/js/registration.js
  Tests: backend/tests/test_registration.py

Module 2 — Face Capture & Embedding Generation
  cv_ml/face_detector/detector.py   ← implement FaceDetector
  cv_ml/face_detector/aligner.py    ← implement align()
  cv_ml/embeddings/extractor.py     ← implement EmbeddingExtractor
  cv_ml/embeddings/store.py         ← implement save() / load()
  backend/app/modules/face_recognition/service.py ← generate_embedding()

Module 3 — Multi-Face Recognition
  cv_ml/embeddings/store.py         ← implement find_closest()
  backend/app/modules/face_recognition/service.py ← recognize_faces()

Module 4 — Anti-Spoofing / Liveness Detection
  cv_ml/liveness/liveness_detector.py ← implement check()
  backend/app/modules/anti_spoofing/service.py

Module 5 — Automatic Attendance Marking
  backend/app/modules/attendance/service.py ← mark_attendance()
  backend/app/routes/attendance_routes.py
  frontend/templates/pages/attendance.html
  frontend/static/js/attendance.js

Module 6 — Multiple Subjects
  Subjects CRUD via registration_routes / subjects page
  backend/app/models/subject.py (already defined)

Module 7 — Duplicate Attendance Prevention
  DB unique constraint: uq_attendance_session (already in schema)
  In-memory session cache in attendance/service.py

Module 8 — Attendance Analytics
  backend/app/modules/analytics/service.py
  backend/app/routes/analytics_routes.py
  frontend/templates/pages/analytics.html
  frontend/static/js/analytics.js

Module 9 — ML Prediction + Gradient Descent
  cv_ml/prediction_models/gradient_descent.py  ← implement run() / step()
  cv_ml/prediction_models/feature_engineering.py
  cv_ml/prediction_models/attendance_predictor.py ← train() / predict()
  cv_ml/prediction_models/model_evaluator.py
  backend/app/modules/prediction/service.py

Module 10 — Risk Prediction (low / medium / high)
  AttendancePredictor._assign_risk()
  backend/app/modules/prediction/service.py → predict_attendance()

Module 11 — Trend Prediction
  AttendancePredictor.predict_trend()

Module 12 — Subject-wise Prediction
  Loop predict_attendance() over all enrolled subjects

Module 13 — What-If Simulation
  AttendancePredictor.predict_what_if()
  frontend/templates/pages/prediction.html  (what-if panel)
  frontend/static/js/prediction.js
```

---

## 6. Database Schema

Six tables; relationships shown below:

```
students ──< student_subjects >── subjects
    │                                  │
    └──< attendance_records >──────────┘
    │
    └──< attendance_predictions >── subjects
```

| Table | Purpose |
|-------|---------|
| `students` | Registration details + face embedding path |
| `subjects` | Subject catalogue per department/semester |
| `student_subjects` | Many-to-many enrolment |
| `attendance_records` | One row per student per class session |
| `attendance_predictions` | ML prediction results |
| `audit_log` | Immutable event trail |

Duplicate attendance is prevented at the DB level via a **unique constraint**
on `(student_id, subject_id, session_date, session_slot)`.

---

## 7. CV/ML Pipeline

```
Camera Frame
     │
     ▼
FaceDetector.detect()          ← OpenCV DNN / MTCNN / RetinaFace
     │  list[FaceDetection]
     ▼
align()                        ← rotate + crop to 112×112
     │  aligned face crops
     ▼
LivenessDetector.check()       ← texture score + CNN score (fused)
     │  {is_live, score}
     ▼  (if live)
EmbeddingExtractor.extract()   ← FaceNet / ArcFace  →  128/512-d vector
     │  L2-normalised embedding
     ▼
EmbeddingStore.find_closest()  ← cosine distance vs. registered embeddings
     │  {student_id, confidence}
     ▼
AttendanceRecord saved to DB   ← duplicate prevented by unique constraint
```

---

## 8. ML Prediction & Gradient Descent

The prediction model is **Logistic Regression trained from scratch** using
a custom Mini-Batch Gradient Descent optimiser — no sklearn for the core
training loop, so the mathematical steps are explicit.

### Features (5)

| Feature | Description |
|---------|-------------|
| `current_percentage` | Attended / conducted so far |
| `classes_remaining` | Total classes − conducted so far |
| `recent_trend` | Attendance % in last 14 days |
| `absence_streak` | Max consecutive absences |
| `day_of_week_pattern` | Fraction of weekdays with absences |

### Gradient Descent Update Rule

```
Forward pass:  ŷ = σ(X·w + b)
Loss:          L = −mean( y·log(ŷ) + (1−y)·log(1−ŷ) )
Gradients:     ∂L/∂w = (1/N) · Xᵀ·(ŷ−y)
               ∂L/∂b = mean(ŷ−y)
Update:        w ← w − α·∂L/∂w
               b ← b − α·∂L/∂b
```

Three variants: **BGD** (full batch), **SGD** (1 sample), **MBGD** (default, batch=32).

### Risk Levels

| P(attendance ≥ 75%) | Risk Level |
|---------------------|------------|
| ≥ 0.60 | 🟢 Low |
| 0.30 – 0.60 | 🟡 Medium |
| < 0.30 | 🔴 High |

---

## 9. Getting Started

### Prerequisites

- Python 3.11+
- MySQL 8.0+
- A webcam (for attendance marking)

### Installation

```bash
# 1. Clone / open the project
cd "smart attendance"

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / Mac

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install the project as an editable package
pip install -e .

# 5. Configure environment variables
#    Edit .env with your MySQL credentials
notepad .env

# 6. Initialise the database (create DB + run migrations)
python scripts/init_db.py

# 7. (Optional) Load sample data for development
python scripts/init_db.py --seed

# 8. Start the development server
python run.py
```

Open your browser at **http://127.0.0.1:5000**

---

## 10. Development Workflow

```bash
# Run migrations after pulling new changes
python scripts/migrate.py up

# Check migration status
python scripts/migrate.py status

# Re-generate larger synthetic attendance dataset
python scripts/generate_seed_data.py --weeks 10

# Run the test suite
pytest

# Run a specific test file
pytest backend/tests/test_registration.py -v
```

### Module-by-module development cycle

```
1. Read the service stub  (backend/app/modules/<name>/service.py)
2. Implement the functions
3. Wire up the route      (backend/app/routes/<name>_routes.py)
4. Test via pytest        (backend/tests/test_<name>.py)
5. Connect the frontend   (frontend/static/js/<name>.js)
6. Manual smoke test in browser
7. Move to next module ✓
```

---

## 11. API Reference

All API endpoints return:
```json
{ "status": "success|error", "message": "...", "data": { ... } }
```

| Method | Endpoint | Description | Module |
|--------|----------|-------------|--------|
| POST | `/api/registration/register` | Register new student | 1 |
| GET | `/api/registration/students` | List all students | 1 |
| GET | `/api/registration/students/<id>` | Get one student | 1 |
| POST | `/api/attendance/mark` | Mark attendance from frame | 5 |
| GET | `/api/attendance/summary` | Attendance summary | 6 |
| GET | `/api/analytics/overview` | Overall stats | 8 |
| GET | `/api/analytics/subject/<id>` | Subject-level stats | 8 |
| GET | `/api/analytics/at-risk` | At-risk students | 8 |
| GET | `/api/analytics/trend` | Attendance trend data | 8 |
| GET | `/api/prediction/predict` | Predict for student+subject | 9 |
| GET | `/api/prediction/what-if` | What-if simulation | 13 |
| POST | `/api/prediction/train` | Trigger model retraining | 9 |

---

## 12. Environment Variables

See `.env.example` for the full list. Key variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `SECRET_KEY` | *(required)* | Flask session secret |
| `MYSQL_PASSWORD` | *(required)* | MySQL root password |
| `MYSQL_DATABASE` | `smart_attendance` | Database name |
| `FACE_DETECTOR_BACKEND` | `opencv_dnn` | Detection backend |
| `FACE_RECOGNITION_THRESHOLD` | `0.6` | Match distance cutoff |
| `LIVENESS_THRESHOLD` | `0.6` | Live/spoof decision boundary |
| `AT_RISK_THRESHOLD` | `75.0` | Attendance % warning level |
| `DEBUG` | `true` | Flask debug mode |

---

*Built as a college project demonstrating Computer Vision, Machine Learning,
and full-stack web development.*

## Dataset Attribution

The academic performance prediction module uses the Student Performance Dataset from the UCI Machine Learning Repository.

- **Author:** Paulo Cortez (2008)
- **License:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Source:** https://doi.org/10.24432/C5TG7T

The dataset is used for model training, academic research and educational demonstration.


## Third-Party Models and Acknowledgements

- **YuNet:** Pretrained face detection model from OpenCV Zoo (MIT License).
- **SFace:** Pretrained face recognition model from OpenCV Zoo (Apache License 2.0).

Source: https://github.com/opencv/opencv_zoo

The respective model licenses are included in `cv_ml/face_detector/models/`.