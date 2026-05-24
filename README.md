# SpamShield — Real ML Spam Detection (SVM + ANN)

Dual-model SMS spam classifier with a web UI backed by **real** scikit-learn models (not simulated JavaScript).

## What runs where

| Component | Role |
|-----------|------|
| `ml_core.py` | Load data, TF-IDF, train SVM + MLP, save/load models, predict |
| `app.py` | Flask server + REST API + serves the UI |
| `spam_detection_ui.html` | Dashboard (must open via server, not double-click) |
| `spam_detection.py` | Standalone training script + plots (optional) |
| `models/` | Saved `spam_models.joblib` + `metrics.json` (created on first run) |

## Quick start

```powershell
cd "c:\Users\LENOVO\OneDrive\Attachments\Desktop\AML"
pip install -r requirements.txt
python app.py
```

Open in your browser: **http://127.0.0.1:5000**

First startup trains both models (~30 seconds). Later runs load saved models instantly.

## Real dataset (recommended)

Download the [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and save as:

```
AML/spam.csv
```

Columns: `v1` (ham/spam), `v2` (message). Without this file, a synthetic dataset is used for demo training.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/health` | GET | Server + dataset info |
| `/api/metrics` | GET | Real accuracy, precision, recall, F1, confusion matrix |
| `/api/predict` | POST | `{"message": "your text"}` → SVM + ANN predictions |
| `/api/retrain` | POST | Force retrain and refresh metrics |

## Commands

```powershell
# Train only (no server)
python app.py --train-only

# Force retrain on startup
python app.py --retrain

# Original script (terminal + PNG chart)
python spam_detection.py
```

## Important

- **Do not** open `spam_detection_ui.html` by double-clicking — the browser cannot call the ML API from a `file://` page.
- Always use **`python app.py`** and visit **http://127.0.0.1:5000**.

## Project structure

```
AML/
├── app.py                  # Start here
├── ml_core.py              # ML pipeline
├── spam_detection.py       # CLI training + matplotlib dashboard
├── spam_detection_ui.html  # Web UI
├── requirements.txt
├── README.md
└── models/                 # Auto-created
    ├── spam_models.joblib
    └── metrics.json
```
