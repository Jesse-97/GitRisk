from pathlib import Path

import joblib

MODELS_DIR = Path(__file__).parent / "models"


def load_models():
    return {name: joblib.load(MODELS_DIR / f"lgbm_{name}.joblib") for name in ("full", "early")}
