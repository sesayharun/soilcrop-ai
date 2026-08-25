import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
    SQLALCHEMY_DATABASE_URI = os.getenv("DATABASE_URL", "sqlite:///soilcrop.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MODEL_PATH = BASE_DIR / "artifacts" / "crop_model.joblib"
    METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
    FEATURE_IMPORTANCE_PATH = BASE_DIR / "artifacts" / "feature_importance.csv"
    WTF_CSRF_TIME_LIMIT = 3600
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.getenv("FLASK_ENV") == "production"
