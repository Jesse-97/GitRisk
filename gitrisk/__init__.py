import json
from pathlib import Path

import joblib

MODELS_DIR = Path(__file__).parent / "models"


def load_models():
    return {name: joblib.load(MODELS_DIR / f"lgbm_{name}.joblib") for name in ("full", "early")}


def load_metrics():
    p = MODELS_DIR / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
