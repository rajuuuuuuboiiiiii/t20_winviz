"""Load the saved models and predict, so every script predicts the same way."""
import json
import pickle

import numpy as np
import pandas as pd

from src.config import MODELS_DIR


def load_models() -> tuple[dict, dict]:
    chosen = json.loads((MODELS_DIR / "chosen.json").read_text())
    models = {}
    for name in ["logistic", "gbm"]:
        with open(MODELS_DIR / f"{name}.pkl", "rb") as f:
            models[name] = pickle.load(f)
    return models, chosen


def predict(models: dict, chosen: dict, name: str, rows: pd.DataFrame) -> np.ndarray:
    """Chase win probability for each row, using that model's own feature list."""
    feats = chosen[name]["features"]
    return models[name].predict_proba(rows[feats])[:, 1]
