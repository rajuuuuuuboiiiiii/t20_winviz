"""Step 7: metrics table and calibration plot (Phase 5).

Usage (from the repo root):
    python -m src.evaluate                 # validation year (run as often as you like)
    python -m src.evaluate --split test    # test years: ONCE, after Prompt 5.4

The test run writes reports/TEST_SCORED. A second test run is refused unless you
pass --force, so the "score the test set once" rule is enforced by code.
"""
import argparse
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotstyle
from src.config import FIG_DIR, LABEL, REPORTS_DIR
from src.features import load_dataset
from src.metrics import score
from src.models import load_models, predict
from src.plotstyle import BLUE, MUTED, ORANGE

COLORS = {"gbm": BLUE, "logistic": ORANGE}
NAMES = {"gbm": "gradient boosting", "logistic": "logistic regression"}
BIN_EDGES = np.linspace(0, 1, 11)   # 10 equal-width bins: 0-0.1, ..., 0.9-1.0


def calibration_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """For each predicted-probability bin: mean prediction, observed win rate, count."""
    bins = np.clip(np.digitize(p, BIN_EDGES[1:-1]), 0, 9)  # bin index 0..9
    t = pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin").agg(
        mean_pred=("p", "mean"), observed=("y", "mean"), count=("y", "size"))
    # 95% interval for the observed rate, treating rows as independent. Rows of
    # one match are correlated, so the true interval is WIDER than this.
    t["se"] = np.sqrt(t["observed"] * (1 - t["observed"]) / t["count"])
    return t.reset_index()


def plot_calibration(tables: dict, split: str):
    fig, (ax, axc) = plt.subplots(2, 1, figsize=(6.5, 7.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    width = 0.035
    for i, (name, t) in enumerate(tables.items()):
        ax.errorbar(t["mean_pred"], t["observed"], yerr=1.96 * t["se"], color=COLORS[name],
                    marker="o", ms=5, capsize=2, label=NAMES[name])
        offset = (i - 0.5) * width
        axc.bar(BIN_EDGES[:-1][t["bin"]] + 0.05 + offset, t["count"], width=width,
                color=COLORS[name])
    ax.set_ylabel("observed chase win rate")
    ax.set_title(f"Calibration on {split} rows (10 equal-width bins)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    axc.set_xlabel("predicted chase win probability")
    axc.set_ylabel("rows per bin")
    path = FIG_DIR / f"calibration_{split}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["valid", "test"], default="valid")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    marker = REPORTS_DIR / "TEST_SCORED"
    if args.split == "test":
        if marker.exists() and not args.force:
            raise SystemExit(f"Test set already scored ({marker.read_text().strip()}). "
                             "Re-scoring it turns it into a second validation set. "
                             "Pass --force only if you accept that and say so in the README.")
        marker.write_text(f"scored at {datetime.now().isoformat(timespec='seconds')}\n")

    plotstyle.apply()
    df = load_dataset()
    models, chosen = load_models()
    rows = df[df["split"] == args.split]
    y = rows[LABEL].to_numpy()

    results, tables = [], {}
    for name in ["logistic", "gbm"]:
        p = predict(models, chosen, name, rows)
        m = score(rows[LABEL], p, rows["match_id"], chosen["base_rate_train"])
        results.append({"model": name, **m})
        # Same metrics per competition: drift could hit IPL and T20Is differently.
        for comp, part in rows.assign(p=p).groupby("competition"):
            mc = score(part[LABEL], part["p"].to_numpy(), part["match_id"],
                       chosen["base_rate_train"])
            results.append({"model": f"{name} [{comp}]", **mc})
        tables[name] = calibration_table(y, p)
        tables[name].to_csv(REPORTS_DIR / f"calibration_{args.split}_{name}.csv", index=False)

    out = pd.DataFrame(results)
    out.to_csv(REPORTS_DIR / f"metrics_{args.split}.csv", index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\ncalibration (gbm):")
    print(tables["gbm"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("figure:", plot_calibration(tables, args.split))


if __name__ == "__main__":
    main()
