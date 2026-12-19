"""Step 10 (optional): uncertainty band around one match's curve (Prompt 6.6).

Resample WHOLE training matches with replacement, refit gradient boosting with
the chosen settings, predict the chosen match, repeat. The 5th-95th percentile
of those predictions at each ball is the band.

Usage (from the repo root):
    python -m src.bootstrap --match-id ipl_1426274 --split valid --n 50
Expected output: progress lines, then a stability check comparing the band from
the first half of the resamples with the band from all of them, and
reports/figures/curve_<match_id>_band.png.
Runtime: about 1-2 seconds per resample on a 4-core machine.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import plotstyle
from src.config import FIG_DIR, LABEL, MATCHES_CSV, RANDOM_STATE, REPORTS_DIR
from src.curves import plot_curve
from src.features import load_dataset
from src.models import load_models, predict
from src.train import MONOTONE


def band_from(preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(preds, 5, axis=0), np.percentile(preds, 95, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", required=True)
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--n", type=int, default=50, help="number of resamples")
    args = ap.parse_args()
    if args.split == "test" and not (REPORTS_DIR / "TEST_SCORED").exists():
        raise SystemExit("Score the test set first: python -m src.evaluate --split test")

    plotstyle.apply()
    df = load_dataset()
    models, chosen = load_models()
    cfg = chosen["gbm"]
    feats = cfg["features"]
    mono = [MONOTONE[f] for f in feats] if cfg["monotonic"] else None

    train = df[df["split"] == "train"].reset_index(drop=True)
    X_all, y_all = train[feats].to_numpy(), train[LABEL].to_numpy()
    # Row positions of each match, so a resampled match brings ALL its rows.
    positions = list(train.groupby("match_id").indices.values())

    g = df[(df["split"] == args.split) & (df["match_id"] == args.match_id)]
    g = g.sort_values("ball_index").reset_index(drop=True)
    if g.empty:
        raise SystemExit(f"{args.match_id} is not in the {args.split} split")
    X_match = g[feats]

    rng = np.random.default_rng(RANDOM_STATE)
    preds = np.empty((args.n, len(g)))
    t0 = time.time()
    for b in range(args.n):
        pick = rng.integers(0, len(positions), size=len(positions))  # matches, with replacement
        rows = np.concatenate([positions[i] for i in pick])
        model = HistGradientBoostingClassifier(
            learning_rate=cfg["learning_rate"], max_iter=cfg["n_trees"],
            early_stopping=False, monotonic_cst=mono, random_state=RANDOM_STATE,
            **cfg["params"])
        model.fit(pd.DataFrame(X_all[rows], columns=feats), y_all[rows])
        preds[b] = model.predict_proba(X_match)[:, 1]
        if (b + 1) % 10 == 0 or b == 0:
            print(f"resample {b + 1}/{args.n} ({time.time() - t0:.0f}s)")

    lo, hi = band_from(preds)
    half_lo, half_hi = band_from(preds[: args.n // 2])
    width = 100 * (hi - lo)
    print(f"band width in points: median {np.median(width):.1f}, "
          f"90th percentile {np.percentile(width, 90):.1f}, max {width.max():.1f}")
    shift = 100 * np.mean(np.abs(hi - half_hi) + np.abs(lo - half_lo)) / 2
    print(f"stability: band edges move {shift:.1f} points on average between "
          f"{args.n // 2} and {args.n} resamples (aim for under ~1 point)")

    g["p_gbm"] = predict(models, chosen, "gbm", g)
    mrow = pd.read_csv(MATCHES_CSV).set_index("match_id").loc[args.match_id]
    path = FIG_DIR / f"curve_{args.match_id}_band.png"
    plot_curve(g, mrow, path, band=(lo, hi))
    print("figure:", path)


if __name__ == "__main__":
    main()
