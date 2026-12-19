"""Phase 8.4: redraw the win-probability curve from a live CSV.

Usage (from the repo root):
    python -m src.live_plot reports/live/1426274.csv            # draw once
    python -m src.live_plot reports/live/1426274.csv --watch 5  # redraw every 5 s
Writes reports/figures/live_<csv name>.png. --watch stops by itself when the
CSV's last row says the chase is decided, or on Ctrl+C.
"""
import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src import plotstyle
from src.config import FIG_DIR
from src.plotstyle import BLUE, MUTED, ORANGE

FINAL = {"chase_won", "chase_lost", "complete", "super_over"}  # tie may be followed by a super over


def draw(csv_path: Path) -> tuple[Path, str]:
    df = pd.read_csv(csv_path, keep_default_na=False)
    if df.empty:
        return None, ""
    df["x"] = df["legal_balls"].astype(float) / 6
    p = pd.to_numeric(df["p_chase_win"], errors="coerce")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(20.1, 0.5, "50%", color=MUTED, fontsize=8, va="center")
    # Only model predictions form the line. NaN elsewhere breaks the line, so it
    # never bridges a stretch where the model was not used.
    model_p = p.where(df["status"] == "ok")
    ax.plot(df["x"], model_p, color=BLUE, lw=2, label="model win probability")
    last_row = df.iloc[-1]
    if last_row["status"] in ("chase_won", "chase_lost"):
        ax.scatter([last_row["x"]], [p.iloc[-1]], s=60, color=BLUE, edgecolor="white", zorder=4)
        ax.annotate(f"result: {last_row['status'].replace('_', ' ')}", (last_row["x"], p.iloc[-1]),
                    xytext=(-8, 10 if p.iloc[-1] < 0.5 else -16), textcoords="offset points",
                    ha="right", fontsize=8)
    elif last_row["status"] in ("tie", "super_over"):
        ax.annotate("scores level: super over\n(model not used)", (last_row["x"], 0.5),
                    xytext=(-8, -30), textcoords="offset points", ha="right", fontsize=8)
    # Rows with a warning: orange tick at the top, so a reader sees where data was suspect.
    warn = df["warnings"].astype(str).str.len() > 0
    for x in df.loc[warn, "x"]:
        ax.plot([x, x], [0.96, 1.0], color=ORANGE, lw=2)
    if warn.any():
        ax.plot([], [], color=ORANGE, lw=2, label="feed warning (see CSV)")
    # Rows where the model was deliberately not used (revised target, super over).
    withheld = df["status"] == "revised_target"
    if withheld.any():
        x0, x1 = df.loc[withheld, "x"].min(), df["x"].max()
        ax.axvspan(x0, x1, color=MUTED, alpha=0.12, lw=0,
                   label="prediction withheld (revised target)")
    last = df.iloc[-1]
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("overs bowled in the chase")
    ax.set_ylabel("chase win probability")
    ax.set_title(f"Live: {last['batting_team']} chasing {last['target_runs']} "
                 f"({last['runs']}/{last['wickets']} after {last['overs']} ov, {last['status']})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"live_{csv_path.stem}.png"   # one figure per CSV, never overwritten by another run
    fig.savefig(out)
    plt.close(fig)
    return out, last["status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--watch", type=float, default=None, help="redraw every N seconds")
    args = ap.parse_args()
    plotstyle.apply()
    path = Path(args.csv)
    while True:
        if path.exists():
            out, status = draw(path)
            print(f"drew {out} (last status: {status})")
            if args.watch is None or status in FINAL:
                break
        elif args.watch is None:
            raise SystemExit(f"{path} does not exist yet")
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
