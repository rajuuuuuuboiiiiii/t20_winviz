"""Step 6: fit the logistic baseline and gradient boosting; tune on validation only.

Usage (from the repo root):
    python -m src.train
Writes models/logistic.pkl, models/gbm.pkl, models/chosen.json and
reports/validation_results.csv. Test rows are never loaded into a model here.
"""
import json
import pickle
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (BASE_FEATURES, EXTRA_FEATURES, LABEL, MODELS_DIR,
                        RANDOM_STATE, REPORTS_DIR)
from src.features import load_dataset, split_xy
from src.metrics import score

FEATURE_SETS = {"base": BASE_FEATURES}
for _name, _cols in EXTRA_FEATURES.items():
    FEATURE_SETS[f"base+{_name}"] = BASE_FEATURES + _cols

# Small grid (Prompt 4.1). Learning rate is fixed; the number of trees is chosen
# by early stopping on the validation year, not by the grid.
GBM_GRID = {
    "max_leaf_nodes": [15, 31, 63],   # how complex each tree can be
    "min_samples_leaf": [50, 500],    # smallest group of rows a leaf may describe
    "l2_regularization": [0.0, 1.0],  # shrinks leaf values toward 0
}
LEARNING_RATE = 0.1
MAX_TREES = 400

# Win probability must go DOWN as runs_needed / wickets / rrr go up and UP as
# balls_remaining goes up (all else equal). +1 = increasing, -1 = decreasing.
# crr is +1: with the target fixed, scoring more runs lowers runs_needed and
# rrr and raises crr, so all three must agree or "more runs" can LOWER the
# probability. With crr left free (0) that happened: 22/0 after 2 overs gave
# 25%, 30/0 gave 18%. Holding runs_needed and balls fixed, a higher crr means
# a higher target was already chased down this far, i.e. strong batting.
MONOTONE = {"runs_needed": -1, "balls_remaining": 1, "wickets_lost": -1,
            "rrr": -1, "crr": 1, "target": 0, "is_ipl": 0,
            "is_women": 0}


def make_logistic():
    # Scaling puts features on one scale so the solver converges and the
    # coefficients are comparable. It is fit on train only, inside the pipeline.
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def fit_gbm_early_stopped(X_tr, y_tr, X_va, y_va, params, monotonic=None):
    """Fit up to MAX_TREES trees, then pick the tree count with the best
    validation log loss. sklearn's built-in early stopping holds out a RANDOM
    10% of rows, which would put rows of one match on both sides, so we use
    the validation YEAR instead via staged predictions."""
    model = HistGradientBoostingClassifier(
        learning_rate=LEARNING_RATE, max_iter=MAX_TREES, early_stopping=False,
        monotonic_cst=monotonic, random_state=RANDOM_STATE, **params)
    model.fit(X_tr, y_tr)
    losses = [log_loss(y_va, p[:, 1], labels=[0, 1])
              for p in model.staged_predict_proba(X_va)]
    best_iter = int(np.argmin(losses)) + 1
    # Refit with exactly best_iter trees. With no row subsampling the fit is
    # deterministic, so this equals the staged model at best_iter.
    final = HistGradientBoostingClassifier(
        learning_rate=LEARNING_RATE, max_iter=best_iter, early_stopping=False,
        monotonic_cst=monotonic, random_state=RANDOM_STATE, **params)
    final.fit(X_tr, y_tr)
    return final, best_iter, min(losses)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    base_rate = df.loc[df["split"] == "train", LABEL].mean()
    results = []

    # ---------------- logistic baseline: one fit per feature set
    best_lr = None
    for fs_name, feats in FEATURE_SETS.items():
        X_tr, y_tr, _ = split_xy(df, feats, "train")
        X_va, y_va, va = split_xy(df, feats, "valid")
        model = make_logistic().fit(X_tr, y_tr)
        m = score(y_va, model.predict_proba(X_va)[:, 1], va["match_id"], base_rate)
        results.append({"model": "logistic", "features": fs_name, **m})
        print(f"logistic  {fs_name:12s} val log loss {m['log_loss']:.4f}")
        if best_lr is None or m["log_loss"] < best_lr[0]:
            best_lr = (m["log_loss"], fs_name, model)

    # ---------------- gradient boosting: grid x feature set, early stopping on valid
    best_gb = None
    for fs_name, feats in FEATURE_SETS.items():
        X_tr, y_tr, _ = split_xy(df, feats, "train")
        X_va, y_va, va = split_xy(df, feats, "valid")
        for values in product(*GBM_GRID.values()):
            params = dict(zip(GBM_GRID.keys(), values))
            t0 = time.time()
            model, n_trees, _ = fit_gbm_early_stopped(X_tr, y_tr, X_va, y_va, params)
            m = score(y_va, model.predict_proba(X_va)[:, 1], va["match_id"], base_rate)
            results.append({"model": "gbm", "features": fs_name, "n_trees": n_trees,
                            "monotonic": False, **params, **m})
            print(f"gbm {fs_name:12s} {params} trees={n_trees:3d} "
                  f"val log loss {m['log_loss']:.4f} ({time.time() - t0:.0f}s)")
            if best_gb is None or m["log_loss"] < best_gb["log_loss"]:
                best_gb = {"log_loss": m["log_loss"], "features": fs_name,
                           "params": params, "n_trees": n_trees, "monotonic": False,
                           "model": model}

    # ---------------- one more variant: best config with monotonic constraints
    feats = FEATURE_SETS[best_gb["features"]]
    X_tr, y_tr, _ = split_xy(df, feats, "train")
    X_va, y_va, va = split_xy(df, feats, "valid")
    mono = [MONOTONE[f] for f in feats]
    model, n_trees, _ = fit_gbm_early_stopped(X_tr, y_tr, X_va, y_va,
                                              best_gb["params"], monotonic=mono)
    m = score(y_va, model.predict_proba(X_va)[:, 1], va["match_id"], base_rate)
    results.append({"model": "gbm", "features": best_gb["features"], "n_trees": n_trees,
                    "monotonic": True, **best_gb["params"], **m})
    print(f"gbm monotonic {best_gb['params']} trees={n_trees} val log loss {m['log_loss']:.4f}")
    # ALWAYS keep the monotonic model. It can never say "losing a wicket helps"
    # or "needing more runs helps". History: the first rule was "keep it unless
    # it is > 0.001 log loss worse". After women's T20Is were added it cost
    # 0.0013 and was dropped; the unconstrained model then raised the chase
    # probability after a wicket in 4.9% of validation states (worst +35
    # points). We made monotonicity a requirement AFTER seeing that, so the
    # change is post hoc and is disclosed in DECISIONS.md. (Once crr was also
    # constrained the cost fell to 0.0006, inside the old rule anyway.) The
    # unconstrained score stays in validation_results.csv for comparison.
    best_gb.update(log_loss=m["log_loss"], n_trees=n_trees, monotonic=True, model=model)

    # ---------------- save
    with open(MODELS_DIR / "logistic.pkl", "wb") as f:
        pickle.dump(best_lr[2], f)
    with open(MODELS_DIR / "gbm.pkl", "wb") as f:
        pickle.dump(best_gb["model"], f)
    chosen = {
        "base_rate_train": base_rate,
        "logistic": {"features": FEATURE_SETS[best_lr[1]], "feature_set": best_lr[1]},
        "gbm": {"features": FEATURE_SETS[best_gb["features"]],
                "feature_set": best_gb["features"], "params": best_gb["params"],
                "n_trees": best_gb["n_trees"], "monotonic": best_gb["monotonic"],
                "learning_rate": LEARNING_RATE},
    }
    (MODELS_DIR / "chosen.json").write_text(json.dumps(chosen, indent=2))
    pd.DataFrame(results).to_csv(REPORTS_DIR / "validation_results.csv", index=False)
    print("\nchosen:", json.dumps({k: v for k, v in chosen.items()}, indent=2))


if __name__ == "__main__":
    main()
