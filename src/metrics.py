"""One metric function used by every model, so comparisons are like for like."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


def match_weights(match_ids: pd.Series) -> np.ndarray:
    """Weight each row by 1 / (rows in its match), so every match counts once.
    Without this, long chases (often losses) dominate the average."""
    counts = match_ids.map(match_ids.value_counts())
    return (1.0 / counts).to_numpy()


def score(y: pd.Series, p: np.ndarray, match_ids: pd.Series, base_rate: float) -> dict:
    """Log loss, Brier score and the base-rate log loss on the same rows.

    base_rate must come from TRAIN, never from the rows being scored.
    """
    p = np.clip(p, 1e-6, 1 - 1e-6)  # log(0) is -infinity; clip to keep it finite
    w = match_weights(match_ids)
    base = np.full(len(y), base_rate)
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "base_log_loss": log_loss(y, base, labels=[0, 1]),
        "base_brier": brier_score_loss(y, base),
        "log_loss_match_weighted": log_loss(y, p, sample_weight=w, labels=[0, 1]),
        "rows": len(y),
        "matches": match_ids.nunique(),
    }
