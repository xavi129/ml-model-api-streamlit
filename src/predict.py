from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "customer_churn_model.joblib"


def predict_churn_probability(features: dict[str, int | float | str]) -> float:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Run `python -m src.train` before opening the app.")

    model = joblib.load(MODEL_PATH)
    frame = pd.DataFrame([features])
    return float(model.predict_proba(frame)[0, 1])
