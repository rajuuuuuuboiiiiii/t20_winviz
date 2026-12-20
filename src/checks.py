"""Step 3: assertions that catch parsing mistakes (Prompt 1.4; 8 asked for, plus a 9th).

Each check prints PASS or raises AssertionError with the offending rows, so a
bug stops the pipeline instead of silently reaching the model.

Usage (from the repo root):
    python -m src.checks
Expected output:
    PASS 1 wickets_lost in [0, 9]
    ... (9 lines)
    all checks passed
"""
import pandas as pd

from src.config import BALLS_CSV, BALLS_PER_INNINGS, MATCHES_CSV, SKIPPED_CSV


def check(condition_series: pd.Series, name: str, frame: pd.DataFrame) -> None:
    """Assert that condition_series is True on every row; show bad rows if not."""
    bad = frame[~condition_series]
    assert bad.empty, f"FAIL {name}: {len(bad)} bad rows\n{bad.head()}"
    print(f"PASS {name}")


def run_checks(balls: pd.DataFrame, matches: pd.DataFrame,
               skipped: pd.DataFrame | None = None) -> None:
    # 1. Rows are states BEFORE a ball, so the side is never already all out.
    #    Catches: counting retired-hurt as wickets, or keeping post-innings rows.
    check(balls["wickets_lost"].between(0, 9), "1 wickets_lost in [0, 9]", balls)

    # 2. Ball counter stays inside the innings.
    #    Catches: counting wides/no-balls as legal balls (would push past 120).
    check(balls["balls_remaining"].between(0, BALLS_PER_INNINGS),
          "2 balls_remaining in [0, 120]", balls)

    # 3. One label per match. Catches: a merge that duplicated or mixed matches.
    n_labels = balls.groupby("match_id")["chase_won"].nunique()
    check(n_labels == 1, "3 one label per match", n_labels.to_frame())

    # 4. Before any ball, the chase is not yet complete (runs_needed >= 1).
    #    Catches: an off-by-one target, or rows after the winning hit.
    check(balls["runs_needed"] >= 1, "4 runs_needed >= 1 on every row", balls)

    # 5. Runs, wickets and legal balls never go down within a match.
    #    Catches: rows out of order (bad sort) or two matches sharing an id.
    g = balls.groupby("match_id")
    monotone = (
        (g["runs_so_far"].diff().fillna(0) >= 0)
        & (g["wickets_lost"].diff().fillna(0) >= 0)
        & (g["legal_balls"].diff().fillna(0) >= 0)
    )
    check(monotone, "5 runs/wickets/balls never decrease within a match", balls)

    # 6. Each chase starts from 0 wickets, 0 balls, and 0 runs plus any penalty
    #    runs awarded before the innings (2 women's T20Is start on 10 and 5).
    #    Catches: a dropped first over, or state carried over from another match.
    first = balls[balls["ball_index"] == 0].merge(
        matches[["match_id", "chase_start_runs"]], on="match_id")
    check((first["runs_so_far"] == first["chase_start_runs"]) & (first["wickets_lost"] == 0)
          & (first["legal_balls"] == 0),
          "6 every chase starts at 0 wickets, 0 balls, 0 runs + pre-innings penalties", first)
    assert first["match_id"].nunique() == matches["match_id"].nunique(), \
        "FAIL 6: some matches have no ball_index 0 row"

    # 7. The label agrees with the final score: winners reached the target,
    #    losers did not. Catches: the label read from the wrong team.
    won = matches["chase_won"] == 1
    consistent = (won & (matches["final_runs"] >= matches["target"])) | \
                 (~won & (matches["final_runs"] < matches["target"]))
    check(consistent, "7 label matches final score vs target", matches)

    # 8. Target = first-innings runs + 1 for (almost) all matches. A few legit
    #    exceptions exist (penalty runs, scoring corrections), so we allow <= 1%.
    #    Catches: reading the wrong innings as the chase.
    off = matches["target"] != matches["first_innings_runs"] + 1
    share = off.mean()
    assert share <= 0.01, f"FAIL 8: {share:.1%} of targets != first innings + 1\n" \
                          f"{matches[off].head()}"
    print(f"PASS 8 target == first innings + 1 ({off.sum()} exceptions, {share:.2%})")

    # 9. The parser drops matches whose scoring is self-contradictory. That must
    #    stay rare (<= 0.1%). Catches: a bug in our label or run counting, which
    #    would show up as hundreds of "inconsistent" matches silently dropped.
    if skipped is not None:
        n_bad = int((skipped["reason"] == "inconsistent_scoring").sum())
        share = n_bad / (len(matches) + n_bad)
        assert share <= 0.001, f"FAIL 9: {n_bad} matches ({share:.2%}) dropped as inconsistent"
        print(f"PASS 9 inconsistent-scoring drops are rare ({n_bad} matches, {share:.2%})")

    print("all checks passed")


if __name__ == "__main__":
    balls = pd.read_csv(BALLS_CSV)
    matches = pd.read_csv(MATCHES_CSV)
    skipped = pd.read_csv(SKIPPED_CSV)
    run_checks(balls, matches, skipped)
