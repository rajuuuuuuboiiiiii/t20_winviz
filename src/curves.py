"""Step 9: win-probability curve for one match, plus "why it moved" bars (Phase 6).

Usage (from the repo root):
    python -m src.curves                      # auto-pick a close, swingy TEST match
    python -m src.curves --split valid        # same, from the validation year
    python -m src.curves --match-id ipl_1426312
Writes reports/figures/curve_<match_id>.png and reports/figures/why_<match_id>.png,
and prints the probabilities at the first ball, after each wicket and at the end.

The auto-pick reads model predictions on the chosen split. For --split test,
run it only after you have scored the test set once (src.evaluate --split test).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src import plotstyle
from src.config import BALLS_PER_INNINGS, FIG_DIR, MATCHES_CSV, REPORTS_DIR
from src.features import add_features, load_dataset
from src.models import load_models, predict
from src.plotstyle import BLUE, INK, MUTED, ORANGE

BIG_OVER_RUNS = 15   # an over at or above this many runs gets annotated


DEAD_BAND = 0.05     # wobbles inside 45%-55% do not count as the favourite changing


def favourite_flips(p: np.ndarray) -> list[int]:
    """Indices where the favourite changes. A change counts only once the
    probability has moved clearly to the other side (beyond 0.5 +/- DEAD_BAND),
    so a line hovering at 49%-51% is not counted as 10 swings."""
    flips, side = [], 0
    for i, v in enumerate(p):
        new = 1 if v > 0.5 + DEAD_BAND else -1 if v < 0.5 - DEAD_BAND else side
        if side != 0 and new != side:
            flips.append(i)
        side = new
    return flips


def crossings(p: np.ndarray) -> int:
    return len(favourite_flips(p))


def pick_match(df: pd.DataFrame, matches: pd.DataFrame, split: str) -> str:
    """Criteria (Prompt 6.1): IPL (recognisable teams), a close finish, and the
    most favourite changes. Close = won with <= 3 wickets or <= 4 balls to spare,
    or lost by <= 8 runs."""
    m = matches.set_index("match_id")
    rows = df[(df["split"] == split) & (df["competition"] == "ipl")]
    margin_ok = []
    for mid, g in rows.groupby("match_id"):
        r = m.loc[mid]
        balls_left = BALLS_PER_INNINGS - r["final_legal_balls"]
        close = ((r["chase_won"] == 1 and (10 - r["final_wickets"] <= 3 or balls_left <= 4))
                 or (r["chase_won"] == 0 and r["target"] - 1 - r["final_runs"] <= 8))
        if close:
            margin_ok.append((crossings(g["p_gbm"].to_numpy()), mid))
    if not margin_ok:
        raise SystemExit("no close IPL match found in this split")
    return max(margin_ok)[1]


def state_after(rows: pd.DataFrame) -> pd.DataFrame:
    """The match state just AFTER each delivery (rows hold the state before)."""
    after = rows.copy()
    after["runs_so_far"] = rows["runs_so_far"] + rows["delivery_runs"]
    after["wickets_lost"] = rows["wickets_lost"] + rows["delivery_wickets"]
    after["legal_balls"] = rows["legal_balls"] + rows["delivery_legal"]
    after["balls_remaining"] = (BALLS_PER_INNINGS - after["legal_balls"]).clip(lower=0)
    after["runs_needed"] = after["target"] - after["runs_so_far"]
    return add_features(after)


def is_terminal(s: pd.DataFrame) -> pd.Series:
    """States where the chase is already decided; the model never trained on these."""
    return (s["runs_needed"] <= 0) | (s["wickets_lost"] >= 10) | (s["balls_remaining"] == 0)


def counterfactuals(g: pd.DataFrame, models, chosen, par_over: float) -> pd.DataFrame:
    """For each wicket and big over, the model's probability right after the event
    minus its probability for the same moment with the event undone."""
    after = state_after(g)
    events = []
    # Wickets: same moment, one wicket fewer.
    for i in np.flatnonzero(g["delivery_wickets"].to_numpy() > 0):
        a = after.iloc[[i]]
        if is_terminal(a).iloc[0]:
            continue   # e.g. last-wicket falls: the match is over, nothing to compare
        cf = a.copy()
        cf["wickets_lost"] -= g["delivery_wickets"].iloc[i]
        cf = add_features(cf)
        events.append({"label": f"W {g['delivery'].iloc[i]} {g['player_out'].iloc[i]}",
                       "x": a["legal_balls"].iloc[0] / 6,
                       "effect": predict(models, chosen, "gbm", a)[0]
                       - predict(models, chosen, "gbm", cf)[0]})
    # Big overs: end of the over, with the over's runs replaced by a par over.
    over_runs = g.groupby("over")["delivery_runs"].sum()
    for over, runs in over_runs[over_runs >= BIG_OVER_RUNS].items():
        last = np.flatnonzero(g["over"].to_numpy() == over)[-1]
        a = after.iloc[[last]]
        if is_terminal(a).iloc[0]:
            continue
        cf = a.copy()
        cf["runs_so_far"] -= runs - par_over
        cf["runs_needed"] = cf["target"] - cf["runs_so_far"]
        cf = add_features(cf)
        events.append({"label": f"over {over + 1}: {runs} runs",
                       "x": a["legal_balls"].iloc[0] / 6,
                       "effect": predict(models, chosen, "gbm", a)[0]
                       - predict(models, chosen, "gbm", cf)[0]})
    return pd.DataFrame(events).sort_values("x") if events else pd.DataFrame()


def plot_curve(g, mrow, path, band=None):
    x = np.append(g["legal_balls"].to_numpy() / 6, g["legal_balls"].iloc[-1] / 6
                  + g["delivery_legal"].iloc[-1] / 6)
    p = np.append(g["p_gbm"].to_numpy(), float(mrow["chase_won"]))  # final = result
    fig, ax = plt.subplots(figsize=(11, 4.8))
    if band is not None:
        ax.fill_between(x[:-1], band[0], band[1], color=BLUE, alpha=0.15, lw=0,
                        label="5th-95th percentile (match bootstrap)")
    ax.axhline(0.5, color=MUTED, lw=1, ls="--")
    ax.text(20.1, 0.5, "50%", color=MUTED, fontsize=8, va="center")
    ax.plot(x, p, color=BLUE, lw=2, label=f"{mrow['chasing_team']} chase win probability")
    # Wickets: an x on the line, at the state after the wicket.
    w = np.flatnonzero(g["delivery_wickets"].to_numpy() > 0)
    ax.scatter(x[w + 1], p[w + 1], marker="X", s=60, color=ORANGE, zorder=4,
               edgecolor="white", linewidth=0.8, label="wicket")
    # Big overs: shaded column with the runs.
    over_runs = g.groupby("over")["delivery_runs"].sum()
    for over, runs in over_runs[over_runs >= BIG_OVER_RUNS].items():
        ax.axvspan(over, over + 1, color=MUTED, alpha=0.12, lw=0)
        ax.text(over + 0.5, 0.97, f"{runs}", ha="center", va="top", fontsize=8, color=INK)
    # Favourite changes: small ticks at the bottom.
    for i in favourite_flips(p):
        ax.plot([x[i]] * 2, [0, 0.04], color=INK, lw=1.2)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1)
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("overs bowled in the chase (black ticks at the bottom = favourite changes, "
                  f"beyond 50% \u00b1 {100 * DEAD_BAND:.0f} points)")
    ax.set_ylabel("chase win probability")
    result = "won" if mrow["chase_won"] else "lost"
    ax.set_title(f"{mrow['date']}: {mrow['chasing_team']} chasing {mrow['target']} "
                 f"vs {mrow['bowling_team']} ({result})")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(color=MUTED, alpha=0.12))
    labels.append(f"over with {BIG_OVER_RUNS}+ runs (number = runs)")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=4, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def plot_why(events: pd.DataFrame, title: str, path):
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(events) + 1.5))
    y = np.arange(len(events))[::-1]
    colors = [ORANGE if e < 0 else BLUE for e in events["effect"]]
    ax.barh(y, 100 * events["effect"], color=colors, height=0.6)
    for yi, e in zip(y, events["effect"]):
        ax.text(100 * e + (0.5 if e >= 0 else -0.5), yi, f"{100 * e:+.1f}",
                va="center", ha="left" if e >= 0 else "right", fontsize=8)
    ax.set_yticks(y, events["label"])
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("change in model win probability vs the event undone (points)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    lim = 100 * events["effect"].abs().max() * 1.3
    ax.set_xlim(-lim, lim)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["valid", "test"], default="test")
    ap.add_argument("--match-id")
    args = ap.parse_args()
    if args.split == "test" and not (REPORTS_DIR / "TEST_SCORED").exists():
        raise SystemExit("Score the test set first: python -m src.evaluate --split test")

    plotstyle.apply()
    df = load_dataset()
    matches = pd.read_csv(MATCHES_CSV)
    models, chosen = load_models()
    part = df[df["split"] == args.split].copy()
    part["p_gbm"] = predict(models, chosen, "gbm", part)
    mid = args.match_id or pick_match(part, matches, args.split)
    g = part[part["match_id"] == mid].sort_values("ball_index").reset_index(drop=True)
    mrow = matches.set_index("match_id").loc[mid]

    # Par over = average runs per over in TRAIN (not this match, not test).
    tr = df[df["split"] == "train"]
    par_over = tr.groupby(["match_id", "over"])["delivery_runs"].sum().mean()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_curve(g, mrow, FIG_DIR / f"curve_{mid}.png")
    events = counterfactuals(g, models, chosen, par_over)
    if not events.empty:
        plot_why(events, f"Why the probability moved ({mid}); big overs vs a "
                         f"{par_over:.1f}-run par over", FIG_DIR / f"why_{mid}.png")

    # Numbers for Prompt 6.3.
    after = state_after(g)
    after["p_after"] = np.where(is_terminal(after), np.nan,
                                predict(models, chosen, "gbm", after))
    print(f"match {mid}: {mrow['chasing_team']} chasing {mrow['target']}, "
          f"result {'won' if mrow['chase_won'] else 'lost'}, "
          f"favourite changes: {crossings(g['p_gbm'].to_numpy())}")
    print(f"first ball: {g['p_gbm'].iloc[0]:.3f}")
    for i in np.flatnonzero(g["delivery_wickets"].to_numpy() > 0):
        print(f"after wicket {g['delivery'].iloc[i]:>5s} ({g['player_out'].iloc[i]}): "
              f"{g['p_gbm'].iloc[i]:.3f} -> {after['p_after'].iloc[i]:.3f}")
    print(f"before last ball: {g['p_gbm'].iloc[-1]:.3f}; result: {int(mrow['chase_won'])}")
    if not events.empty:
        print("\nevent effects (points):")
        print(events.assign(effect=100 * events["effect"]).to_string(
            index=False, float_format=lambda v: f"{v:+.1f}"))
    print("figures:", FIG_DIR / f"curve_{mid}.png", FIG_DIR / f"why_{mid}.png")


if __name__ == "__main__":
    main()
