

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, Field, field_validator


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "api" / "model" / "model.pkl"

FEATURE_ORDER = [
    "MONTH",
    "DAY",
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "DEP_MINUTE",
    "ARR_HOUR",
    "IS_WEEKEND",
    "SCHEDULED_TIME",
    "DISTANCE",
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
]

_model = None


def get_model_path() -> Path:
    """Retourne le chemin vers le modèle exporté."""
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def load_model():
    """Charge le pipeline scikit-learn depuis le disque s'il existe."""
    global _model
    model_path = get_model_path()
    if model_path.exists():
        _model = joblib.load(model_path)
    else:
        _model = None
    return _model


def get_model():
    """Retourne le modèle en mémoire ou tente de le charger à la demande."""
    if _model is None:
        return load_model()
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle au démarrage de l'application."""
    load_model()
    yield


app = FastAPI(
    title="FlightPredict API",
    description="API de prédiction des retards de vols (>= 15 minutes à l'arrivée).",
    version="1.0.0",
    lifespan=lifespan,
)


class FlightFeatures(BaseModel):
    """Schéma d'entrée validé pour une demande de prédiction de vol."""

    MONTH: int = Field(..., ge=1, le=12, description="Mois du vol (1 à 12)")
    DAY: int = Field(..., ge=1, le=31, description="Jour du mois (1 à 31)")
    DAY_OF_WEEK: int = Field(..., ge=1, le=7, description="Jour de la semaine (1=lundi à 7=dimanche)")
    DEP_HOUR: int = Field(..., ge=0, le=23, description="Heure de départ prévue (0 à 23)")
    DEP_MINUTE: int = Field(..., ge=0, le=59, description="Minute de départ prévue (0 à 59)")
    ARR_HOUR: int = Field(..., ge=0, le=23, description="Heure d'arrivée prévue (0 à 23)")
    IS_WEEKEND: int = Field(..., ge=0, le=1, description="Indicateur week-end (0 ou 1)")
    SCHEDULED_TIME: float = Field(..., gt=0, description="Durée prévue du vol en minutes")
    DISTANCE: float = Field(..., gt=0, description="Distance du vol en miles")
    AIRLINE: str = Field(..., min_length=2, max_length=5, description="Code IATA de la compagnie")
    ORIGIN_AIRPORT: str = Field(..., min_length=3, max_length=5, description="Code IATA de l'aéroport d'origine")
    DESTINATION_AIRPORT: str = Field(..., min_length=3, max_length=5, description="Code IATA de l'aéroport de destination")

    @field_validator("AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT")
    @classmethod
    def normalize_code(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            raise ValueError("Le code ne peut pas être vide")
        return cleaned

    model_config = {
        "json_schema_extra": {
            "example": {
                "MONTH": 7,
                "DAY": 15,
                "DAY_OF_WEEK": 3,
                "DEP_HOUR": 14,
                "DEP_MINUTE": 30,
                "ARR_HOUR": 17,
                "IS_WEEKEND": 0,
                "SCHEDULED_TIME": 375.0,
                "DISTANCE": 2475.0,
                "AIRLINE": "AA",
                "ORIGIN_AIRPORT": "JFK",
                "DESTINATION_AIRPORT": "LAX",
            }
        }
    }


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    delay_probability: float


@app.get("/")
def root():
    """Point d'entrée racine de l'API."""
    return {
        "service": "FlightPredict API",
        "version": "1.0.0",
        "endpoints": ["/health", "/predict", "/docs"],
    }


@app.get("/health", response_model=HealthResponse)
def health():
    """Vérifie l'état de l'API et la disponibilité du modèle."""
    model = get_model()
    loaded = model is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(features: FlightFeatures):
    """Prédit si un vol risque d'avoir un retard d'au moins 15 minutes."""
    model = get_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle introuvable. Exportez d'abord le modèle champion vers api/model/model.pkl.",
        )

    payload = features.model_dump()
    input_df = pd.DataFrame([payload])[FEATURE_ORDER]

    pred = int(model.predict(input_df)[0])
    proba = float(model.predict_proba(input_df)[0][1])
    label = "Delayed (>= 15 min)" if pred == 1 else "On time (< 15 min)"

    return PredictionResponse(
        prediction=pred,
        label=label,
        delay_probability=round(proba, 4),
    )
