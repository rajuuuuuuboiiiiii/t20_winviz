"""Step 8: feature importance on the validation year (Prompt 4.4).

Two methods, because each alone misleads:
  1. Single-feature permutation importance (sklearn): shuffle one column, measure
     how much validation log loss gets worse.
  2. Grouped permutation: shuffle correlated columns TOGETHER. runs_needed, rrr and
     crr carry overlapping information; shuffling one leaves the others to cover
     for it, so method 1 understates each of them.
Plus the logistic coefficients on standardized features, for comparison.

Usage (from the repo root):
    python -m src.importance
"""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss

from src.config import LABEL, RANDOM_STATE, REPORTS_DIR
from src.features import load_dataset
from src.models import load_models

GROUPS = {
    "chase difficulty (runs_needed + rrr + crr)": ["runs_needed", "rrr", "crr"],
    "balls_remaining": ["balls_remaining"],
    "wickets_lost": ["wickets_lost"],
    "competition (is_ipl + is_women)": ["is_ipl", "is_women"],
}


def grouped_permutation(model, X, y, groups, n_repeats=5, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    base = log_loss(y, model.predict_proba(X)[:, 1])
    out = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]   # same shuffle for every column in the group
            drops.append(log_loss(y, model.predict_proba(Xp)[:, 1]) - base)
        out.append({"group": name, "log_loss_increase": np.mean(drops),
                    "std": np.std(drops)})
    return pd.DataFrame(out).sort_values("log_loss_increase", ascending=False)


def main():
    df = load_dataset()
    models, chosen = load_models()
    va = df[df["split"] == "valid"]
    lines = []
    for name in ["gbm", "logistic"]:
        feats = chosen[name]["features"]
        X, y = va[feats], va[LABEL]
        pi = permutation_importance(models[name], X, y, scoring="neg_log_loss",
                                    n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        single = pd.DataFrame({"feature": feats, "log_loss_increase": pi.importances_mean,
                               "std": pi.importances_std}).sort_values(
            "log_loss_increase", ascending=False)
        grouped = grouped_permutation(models[name], X, y, GROUPS)
        lines += [f"== {name}: single-feature permutation (validation log loss increase)",
                  single.to_string(index=False, float_format=lambda v: f"{v:.4f}"),
                  f"== {name}: grouped permutation",
                  grouped.to_string(index=False, float_format=lambda v: f"{v:.4f}"), ""]

    lr = models["logistic"]
    coefs = pd.DataFrame({"feature": chosen["logistic"]["features"],
                          "coef_per_sd": lr[-1].coef_[0],
                          "sd_on_train": lr[0].scale_})
    coefs["odds_ratio_per_sd"] = np.exp(coefs["coef_per_sd"])
    lines += ["== logistic coefficients (standardized: change per 1 train SD)",
              coefs.to_string(index=False, float_format=lambda v: f"{v:.3f}"),
              f"intercept: {lr[-1].intercept_[0]:.3f}"]
    text = "\n".join(lines)
    (REPORTS_DIR / "importance_valid.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
