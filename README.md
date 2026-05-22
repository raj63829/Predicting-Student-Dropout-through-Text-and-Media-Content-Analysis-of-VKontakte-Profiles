# DropoutIQ - Student Dropout Prediction System
### Django + Scikit-learn + CatBoost | Final Year ML Project

---

## Project Overview

**DropoutIQ** is a full-stack AI-powered web application that predicts student dropout risk by analysing digital behaviour, academic records, emotion signals, and social network patterns from 9 CSV data sources.

### Modules
| # | Module | Description |
|---|--------|-------------|
| 1 | Model Training | Trains 5 ML classifiers with live console output |
| 2 | Model Evaluation | Accuracy, Precision, Recall, F1-Score, ROC-AUC per model |
| 3 | Confusion Matrix | Visual heatmaps for each classifier |
| 4 | Feature Importance | Bar charts of top 15 predictive features |
| 5 | Model Comparison | Bar, line, radar, and AUC charts across all models |
| 6 | Analytics Dashboard | 6 Chart.js visualisations (pie, bar, radar, line) |
| 7 | Student Risk List | Filterable table with risk badges and progress bars |
| 8 | Prediction Interface | Interactive sliders with live risk indicators |
| 9 | Friend Graph | Force-directed SVG network coloured by risk level |
| 10 | Dataset Upload | Authenticated CSV upload and dataset completeness checks |
| 11 | Reports | Printable report that can be saved as PDF from the browser |
| 12 | Authentication | Login, registration, logout, and Django admin access |

---

## Dataset Structure

Place these CSV files in `predictor/dataset/`:

```
students.csv          - age, gender, department, CGPA, attendance, year
emotions.csv          - joy, sadness, anger, anxiety, neutral scores
music_preferences.csv - pop, rock, rap, classical, electronic
image_features.csv    - educational_space, party_scene, travel_scene, ...
video_features.csv    - webinar_activity, entertainment_activity, social_activity
activity_logs.csv     - daily_posts, avg_screen_time, login_frequency
friends_graph.csv     - student_id -> friend_id edges
social_posts.csv      - text posts (NLP-ready)
dropout_labels.csv    - original binary labels
```

---

## Installation & Setup

### 1. Install Python dependencies

```bash
pip install django pandas numpy scikit-learn catboost \
            matplotlib seaborn networkx joblib imbalanced-learn
```

### 2. Extract and place dataset

```bash
unzip student_dropout_dataset_medium.zip -d predictor/dataset/
```

If the original ZIP is not available, generate the included sample dataset:

```bash
python manage.py generate_sample_dataset --rows 160
```

### 3. Run Django migrations

```bash
python manage.py makemigrations
python manage.py migrate
```

### 4. Start the development server

```bash
python manage.py runserver
```

### 5. Open in browser

```
http://127.0.0.1:8000/
```

---

## Usage Flow

1. **Register or sign in at `/login/`** -> All project pages require authentication.
2. **Navigate to `/upload/`** -> Upload or verify the 9 required CSV files.
3. **Navigate to `/train/`** -> Click "Start Training" to train all 5 models.
4. **Navigate to `/compare/`** -> View bar/line/radar charts comparing all models.
5. **Navigate to `/dashboard/`** -> Analytics overview with 6 chart types.
6. **Navigate to `/students/`** -> Browse the full cohort, filter by risk/department.
7. **Navigate to `/graph/`** -> Interactive friend network visualisation.
8. **Navigate to `/predict/`** -> Enter a student profile and get a risk assessment.
9. **Navigate to `/reports/`** -> Print or save the analytics report as PDF.

---

## Machine Learning Pipeline

### Feature Engineering
- **Academic**: CGPA, attendance, year, department (one-hot encoded)
- **Demographic**: age, gender, hostel, scholarship
- **Emotion**: joy, sadness, anger, anxiety, neutral (0-1 scale)
- **Media**: music genre preferences, image scene classification, video category activity
- **Digital**: daily posts, screen time, login frequency
- **Social-post NLP**: keyword-derived stress, joy, academic, social, and engagement scores
- **Total**: ~35+ features depending on available CSVs

Important note: emotion values are dataset-based CSV features. The project does not run a real BERT/Transformers emotion model by default; social post NLP is a lightweight keyword-based feature extractor for college-project demonstration.

### Target Variable
A domain-informed composite dropout score built from weighted risk factors:
```python
score = (10 - cgpa) * 0.30 +
        (100 - attendance) * 0.25 +
        sadness * 15 + anxiety * 10 +
        entertainment_activity * 8 +
        party_scene * 6 + (1 - webinar_activity) * 8
```
Top 17% of scores are labelled as dropout (matching realistic dropout rates).

### Models Trained
| Model | Key Parameters |
|-------|---------------|
| Random Forest | 150 estimators, class_weight='balanced' |
| Gradient Boosting | 150 estimators, lr=0.08, subsample=0.8 |
| Logistic Regression | C=0.5, balanced weights, max_iter=2000 |
| AdaBoost | 150 estimators, lr=0.8 |
| CatBoost | 150 iterations, class_weights={0:1, 1:5} |

### Risk Classification
```python
if probability > 0.70:   risk = "High Risk"
elif probability > 0.40: risk = "Medium Risk"
else:                    risk = "Low Risk"
```

---

## Project Structure

```
dropout_system/
+-- dropout_system/
|   +-- settings.py
|   +-- urls.py
|   +-- wsgi.py
+-- predictor/
|   +-- templates/predictor/
|   |   +-- base.html          <- Navigation, global styles
|   |   +-- home.html          <- Landing page with best model banner
|   |   +-- train.html         <- Training console + confusion matrices
|   |   +-- upload.html        <- CSV upload and dataset status
|   |   +-- dashboard.html     <- 6-chart analytics dashboard
|   |   +-- compare.html       <- 4-chart model comparison
|   |   +-- student_list.html  <- Filterable student risk table
|   |   +-- predict.html       <- Interactive prediction interface
|   |   +-- graph.html         <- Friend network graph
|   |   +-- reports.html       <- Printable/PDF report
|   +-- ml_pipeline.py         <- Feature engineering, training, prediction
|   +-- models.py              <- Student, Prediction, ModelMetrics models
|   +-- views.py               <- All Django views + API endpoints
|   +-- urls.py                <- URL routing
|   +-- dataset/               <- CSV source files
|   +-- ml_models/             <- Saved .pkl model files
+-- manage.py
+-- db.sqlite3
```

---

## API Endpoints

| Method | URL | Description |
|--------|-----|-------------|
| POST | `/api/train/` | Trigger full model training, returns metrics + images |
| POST | `/api/predict/` | JSON body -> returns probability, risk level, factors |

Prediction API calls also save the result to the `Prediction` table with the logged-in user when available.

### Prediction API Example

```json
POST /api/predict/
{
  "department": "CSE",
  "year": 2,
  "cgpa": 5.5,
  "attendance": 60,
  "gender": "Male",
  "hostel": "No",
  "scholarship": "No",
  "anxiety": 0.7,
  "sadness": 0.5,
  "entertainment_activity": 0.8
}

Response:
{
  "probability": 84.2,
  "risk_level": "High Risk",
  "factors": [
    "Low class attendance (< 65%)",
    "Low academic performance (CGPA < 5.0)",
    "Elevated anxiety levels",
    "High entertainment screen time"
  ]
}
```

---

## Technologies Used

| Layer | Technology |
|-------|-----------|
| Backend Framework | Django 4.x |
| ML Models | Scikit-learn, CatBoost |
| Data Processing | Pandas, NumPy |
| Visualisation (server) | Matplotlib, Seaborn |
| Visualisation (client) | Chart.js 4 |
| Graph Analysis | NetworkX |
| Network Rendering | SVG Force-Directed Graph |
| Database | SQLite3 |
| Fonts | Google Fonts (Syne, DM Sans, Space Mono) |

---

## Academic Notes

This project demonstrates:
- **Supervised ML** with class-imbalance handling
- **Multi-source feature fusion** across heterogeneous datasets
- **Model comparison methodology** (5 classifiers benchmarked)
- **Social Network Analysis** with NetworkX
- **Full-stack web deployment** of ML pipelines via Django REST APIs
- **Responsible AI** - interpretable risk factors alongside probability scores

Suitable for IEEE publication-level demonstration.
