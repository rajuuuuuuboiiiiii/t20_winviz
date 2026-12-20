"""Step 5: exploratory plots (Phase 2). Relationship plots use TRAIN rows only,
so nothing about validation or test outcomes leaks into our choices.

Usage (from the repo root):
    python -m src.eda
Writes reports/figures/eda_*.png and reports/eda_summary.txt, and prints the
base rate and its log loss.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotstyle
from src.config import FIG_DIR, LABEL, MATCHES_CSV, REPORTS_DIR
from src.features import load_dataset
from src.plotstyle import AQUA, BLUE, MUTED, ORANGE


def binned_win_rate(df, col, bins):
    """Mean chase win rate and row count in each bin of `col`."""
    cut = pd.cut(df[col], bins=bins, include_lowest=True)
    out = df.groupby(cut, observed=True)[LABEL].agg(["mean", "size"]).reset_index()
    out["mid"] = [iv.mid for iv in out[col]]
    return out


def plot_rate(ax, table, xlabel, min_rows=500):
    """Line of win rate per bin; bins with fewer than min_rows rows drawn hollow."""
    ok = table["size"] >= min_rows
    ax.plot(table["mid"], table["mean"], color=BLUE, marker="o", ms=4)
    ax.scatter(table.loc[~ok, "mid"], table.loc[~ok, "mean"], s=40,
               facecolor="white", edgecolor=BLUE, zorder=3,
               label=f"fewer than {min_rows} rows")
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("chase win rate (train rows)")
    if (~ok).any():
        ax.legend(loc="best")


def main():
    plotstyle.apply()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    train = df[df["split"] == "train"]
    matches = pd.read_csv(MATCHES_CSV)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    plot_rate(axes[0], binned_win_rate(train, "rrr", np.arange(0, 37, 1.5)),
              "required run rate (runs per over)")
    plot_rate(axes[1], binned_win_rate(train, "wickets_lost", np.arange(-0.5, 10, 1)),
              "wickets lost")
    plot_rate(axes[2], binned_win_rate(train, "balls_remaining", np.arange(0, 121, 6)),
              "balls remaining")
    axes[2].invert_xaxis()  # read left-to-right as the innings goes on
    fig.suptitle("Chase win rate vs match state (train seasons only, every row counted)")
    fig.savefig(FIG_DIR / "eda_win_rate_vs_state.png")
    plt.close(fig)

    # Drift: average first-innings score by year. Uses no labels, all years.
    by_year = matches.groupby(["year", "competition"])["first_innings_runs"].agg(
        ["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = {"ipl": "IPL", "t20i": "men's T20I", "t20i_women": "women's T20I"}
    for comp, color in [("ipl", BLUE), ("t20i", ORANGE), ("t20i_women", AQUA)]:
        part = by_year[by_year["competition"] == comp]
        ax.plot(part["year"], part["mean"], marker="o", ms=4, color=color,
                label=labels[comp])
    ax.set_xlabel("year")
    ax.set_ylabel("average first-innings score")
    ax.set_title("Scoring drift: first-innings runs by year (all splits, no labels used)")
    ax.legend()
    fig.savefig(FIG_DIR / "eda_first_innings_by_year.png")
    plt.close(fig)

    # Base rate and its log loss. If p is the training chase win rate, a model
    # that always predicts p has log loss -[y log p + (1-y) log(1-p)] averaged.
    p = train[LABEL].mean()
    lines = [f"train base rate (rows): {p:.3f}",
             f"train base rate (matches): {train.groupby('match_id')[LABEL].first().mean():.3f}"]
    for split in ["train", "valid"]:
        y = df.loc[df["split"] == split, LABEL]
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        lines.append(f"{split}: always-predict-{p:.3f} log loss = {ll:.4f}")
    lines.append("\nfirst-innings average by year and competition:")
    lines.append(by_year.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    text = "\n".join(lines)
    (REPORTS_DIR / "eda_summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
