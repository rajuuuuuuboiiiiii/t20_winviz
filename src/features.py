"""Step 4: build model features and the time-based split.

Used by every later step through `load_dataset()`, so features and split are
defined in exactly one place.

Usage (from the repo root):
    python -m src.features
Expected output (19-20 Dec 2026 download; IPL + men's and women's T20Is):
           matches    rows  chase_win_rate
    train     3675  407815           0.479
    valid      962  103087           0.436
    test      1939  208563           0.444
    rows with balls_remaining == 0: 11
Note the row-level win rate (0.479) is below the match-level one (0.517): lost
chases usually bat all 120 balls, won chases stop early, so losses get more rows.
"""
import numpy as np
import pandas as pd

from src.config import (BALLS_CSV, BALLS_PER_INNINGS, LABEL, TEST_FIRST_YEAR,
                        TRAIN_LAST_YEAR, VALID_YEAR)


def add_features(balls: pd.DataFrame) -> pd.DataFrame:
    """Add required and current run rate. Uses only the state before the ball."""
    df = balls.copy()
    balls_bowled = BALLS_PER_INNINGS - df["balls_remaining"]
    # Required run rate, runs per over. balls_remaining can be 0 in a handful of
    # rows (a 7-ball over in the data), so we divide by at least 1 ball.
    df["rrr"] = 6 * df["runs_needed"] / np.maximum(df["balls_remaining"], 1)
    # Current run rate. Undefined before the first ball, so we set it to 0 there.
    df["crr"] = np.where(balls_bowled > 0,
                         6 * df["runs_so_far"] / np.maximum(balls_bowled, 1), 0.0)
    # Competition flags. Lets the model learn that IPL, men's T20Is and women's
    # T20Is convert the same match state into wins at different rates (women's
    # scores run lower, so needing 60 off 36 is harder there).
    # Men's T20I is the baseline (both flags 0).
    df["is_ipl"] = (df["competition"] == "ipl").astype(int)
    df["is_women"] = (df["competition"] == "t20i_women").astype(int)
    return df


def assign_split(year: pd.Series) -> pd.Series:
    """Split by calendar year of the match. A match is in exactly one split
    because every row of a match carries the same date."""
    return pd.Series(
        np.select(
            [year <= TRAIN_LAST_YEAR, year == VALID_YEAR, year >= TEST_FIRST_YEAR],
            ["train", "valid", "test"],
            default="unused",
        ),
        index=year.index,
    )


def load_dataset() -> pd.DataFrame:
    # Read labels as text: "0.10" (10th delivery of over 1) must not become 0.1.
    balls = pd.read_csv(BALLS_CSV, dtype={"delivery": str, "player_out": str},
                        keep_default_na=False)
    df = add_features(balls)
    df["split"] = assign_split(df["year"])
    # Guard: no match may straddle two splits.
    assert (df.groupby("match_id")["split"].nunique() == 1).all()
    return df


def split_xy(df: pd.DataFrame, features: list[str], split: str):
    part = df[df["split"] == split]
    return part[features], part[LABEL], part


if __name__ == "__main__":
    df = load_dataset()
    summary = df.groupby("split").agg(
        matches=("match_id", "nunique"), rows=("match_id", "size"),
        chase_win_rate=(LABEL, "mean"),
    ).reindex(["train", "valid", "test"])
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print("rows with balls_remaining == 0:", int((df["balls_remaining"] == 0).sum()))
