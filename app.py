import os
from pathlib import Path
from typing import Literal
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Cell 31 StandardScaler parameters derived from ML-2-Heart.ipynb
CELL31_STATS: dict[str, tuple[float, float]] = {
    "Age": (53.510898, 9.427480),
    "RestingBP": (132.396509, 18.504075),
    "Cholesterol": (244.516331, 53.289554),
    "MaxHR": (136.809369, 25.446466),
    "Oldpeak": (0.720044, 0.989626),
}

CHOLESTEROL_NONZERO_MEAN = 244.6353887399464
RESTING_BP_NONZERO_MEAN = 132.540894

# Model comparison results from Cell 42 of ML-2-Heart.ipynb
NOTEBOOK_BENCHMARKS = [
    {"model": "KNN", "accuracy": 0.8641, "f1_score": 0.8879, "selected": True},
    {"model": "Logistic Regression", "accuracy": 0.8478, "f1_score": 0.8692, "selected": False},
    {"model": "SVM (RBF Kernel)", "accuracy": 0.8370, "f1_score": 0.8611, "selected": False},
    {"model": "Naive Bayes", "accuracy": 0.8261, "f1_score": 0.8476, "selected": False},
    {"model": "Decision Tree", "accuracy": 0.7772, "f1_score": 0.8240, "selected": False},
]

# Dataset summary from Cells 5-16 of ML-2-Heart.ipynb
DATASET_SUMMARY = {
    "rows": 918,
    "original_columns": 12,
    "encoded_features": 16,
    "duplicates": 0,
    "missing_values": 0,
    "zero_cholesterol_imputed": 172,
    "cholesterol_nonzero_mean": 244.64,
    "means": {
        "Age": 53.51,
        "RestingBP": 132.40,
        "Cholesterol_raw": 198.80,
        "Cholesterol_cleaned": 244.64,
        "MaxHR": 136.81,
        "Oldpeak": 0.89,
    },
}

columns: list[str] = joblib.load(BASE_DIR / "columns.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")
knn_model = joblib.load(BASE_DIR / "KNN_heart.pkl")


class PatientInput(BaseModel):
    Age: int = Field(..., ge=18, le=100)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["ASY", "ATA", "NAP", "TA"]
    RestingBP: float = Field(..., ge=0, le=260)
    Cholesterol: float = Field(..., ge=0, le=700)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int = Field(..., ge=40, le=230)
    ExerciseAngina: Literal["Y", "N"]
    Oldpeak: float = Field(..., ge=-3.0, le=8.0)
    ST_Slope: Literal["Up", "Flat", "Down"]


def preprocess_patient(patient: PatientInput) -> tuple[np.ndarray, dict]:
    """Apply exact ML-2-Heart.ipynb cleaning, one-hot encoding, and scaling."""
    chol_imputed = patient.Cholesterol == 0
    bp_imputed = patient.RestingBP == 0

    effective_chol = int(round(CHOLESTEROL_NONZERO_MEAN, 2)) if chol_imputed else int(patient.Cholesterol)
    effective_bp_clean = int(round(RESTING_BP_NONZERO_MEAN)) if bp_imputed else int(patient.RestingBP)
    effective_bp_raw = int(patient.RestingBP)

    feat = {c: 0.0 for c in columns}
    feat["Age"] = (int(patient.Age) - CELL31_STATS["Age"][0]) / CELL31_STATS["Age"][1]
    feat["RestingBP"] = (effective_bp_raw - CELL31_STATS["RestingBP"][0]) / CELL31_STATS["RestingBP"][1]
    feat["Cholesterol"] = (effective_chol - CELL31_STATS["Cholesterol"][0]) / CELL31_STATS["Cholesterol"][1]
    feat["FastingBS"] = float(patient.FastingBS)
    feat["MaxHR"] = (int(patient.MaxHR) - CELL31_STATS["MaxHR"][0]) / CELL31_STATS["MaxHR"][1]
    feat["Oldpeak"] = (int(patient.Oldpeak) - CELL31_STATS["Oldpeak"][0]) / CELL31_STATS["Oldpeak"][1]
    feat["RestinngBP"] = float(effective_bp_clean)

    if patient.Sex == "M":
        feat["Sex_M"] = 1.0
    cp_col = f"ChestPainType_{patient.ChestPainType}"
    if cp_col in feat:
        feat[cp_col] = 1.0
    ecg_col = f"RestingECG_{patient.RestingECG}"
    if ecg_col in feat:
        feat[ecg_col] = 1.0
    if patient.ExerciseAngina == "Y":
        feat["ExerciseAngina_Y"] = 1.0
    slope_col = f"ST_Slope_{patient.ST_Slope}"
    if slope_col in feat:
        feat[slope_col] = 1.0

    x_raw = np.array([[feat[c] for c in columns]], dtype=np.float64)
    x_scaled = scaler.transform(x_raw)

    meta = {
        "cholesterol_imputed": chol_imputed,
        "effective_cholesterol": effective_chol,
        "bp_imputed": bp_imputed,
        "effective_bp": effective_bp_clean,
    }
    return x_scaled, meta


app = FastAPI(title="HeartPredict — Heart Disease Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page frontend application."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> FileResponse:
    """Serve the application favicon to prevent 404 requests."""
    return FileResponse(STATIC_DIR / "favicon.png")


@app.get("/health")
def health() -> dict:
    """Return service health and loaded model metadata."""
    return {"status": "ok", "model": "KNN", "features": len(columns)}


@app.get("/api/metadata")
def get_metadata() -> dict:
    """Return notebook model benchmarks and dataset summary."""
    return {
        "model_name": "KNeighborsClassifier (k=5)",
        "features": columns,
        "benchmarks": NOTEBOOK_BENCHMARKS,
        "dataset_summary": DATASET_SUMMARY,
    }


@app.post("/api/predict")
def predict(patient: PatientInput) -> dict:
    """Predict heart disease risk for a single patient record."""
    x_scaled, meta = preprocess_patient(patient)
    pred = int(knn_model.predict(x_scaled)[0])
    proba = knn_model.predict_proba(x_scaled)[0]

    disease_pct = round(float(proba[1]) * 100, 1)
    healthy_pct = round(float(proba[0]) * 100, 1)

    return {
        "prediction": pred,
        "label": "Heart Disease Detected" if pred == 1 else "No Heart Disease",
        "disease_probability_pct": disease_pct,
        "healthy_probability_pct": healthy_pct,
        "preprocessing": meta,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)
