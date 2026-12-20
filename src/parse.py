"""Step 2: parse every Cricsheet JSON file into two tables.

    data/processed/balls.csv.gz  one row per delivery of the second innings (the chase).
                                 Each row is the match state BEFORE that delivery,
                                 i.e. after the previous ball. That is what a model
                                 would see when predicting.
    data/processed/matches.csv   one row per kept match (target, final score, label).
    data/processed/skipped.csv   every excluded match and the reason.

Usage (from the repo root):
    python -m src.parse
Expected output (exact counts depend on the Cricsheet download date; these are
from the 19-20 Dec 2026 download):
    kept 6576 matches, skipped 609
    skip reasons: {'dls_or_awarded': 222, 'reduced_overs': 162, 'no_result': 129,
                   'tie': 67, 'no_second_innings': 26, 'inconsistent_scoring': 3}
    balls table: 719,465 rows, 20 columns
    chase win rate (per match): 0.508
"""
import json
from pathlib import Path

import pandas as pd

from src.config import (
    BALLS_CSV, BALLS_PER_INNINGS, EXCLUDE_DLS, EXCLUDE_NO_RESULT, EXCLUDE_TIES,
    MATCHES_CSV, NOT_A_WICKET, PROCESSED_DIR, RAW_DIR, REQUIRE_FULL_20_OVER_TARGET,
    SKIPPED_CSV, SOURCES,
)


def is_legal(delivery: dict) -> bool:
    """A ball counts toward the 6-ball over unless it is a wide or a no-ball."""
    extras = delivery.get("extras", {})
    return "wides" not in extras and "noballs" not in extras


def wickets_on(delivery: dict) -> list[dict]:
    """Dismissals on this delivery that count as a wicket lost.

    Cricsheet lists 'retired hurt' / 'retired not out' under wickets too, but the
    batter is not out and may return, so we do not count them.
    """
    return [w for w in delivery.get("wickets", []) if w["kind"] not in NOT_A_WICKET]


def skip_reason(match: dict) -> str | None:
    """Return why a match is excluded, or None if we keep it.

    Order matters only for the reason we report; a match is skipped either way.
    """
    info = match["info"]
    outcome = info["outcome"]
    innings = [inn for inn in match["innings"] if not inn.get("super_over")]

    if EXCLUDE_NO_RESULT and outcome.get("result") == "no result":
        return "no_result"
    if EXCLUDE_TIES and outcome.get("result") == "tie":
        return "tie"
    if EXCLUDE_DLS and "method" in outcome:          # 'D/L' or 'Awarded'
        return "dls_or_awarded"
    if len(innings) < 2 or "target" not in innings[1]:
        return "no_second_innings"
    if REQUIRE_FULL_20_OVER_TARGET and innings[1]["target"].get("overs") != 20:
        return "reduced_overs"
    if "winner" not in outcome:
        return "no_winner"
    if not innings[1].get("overs"):
        return "empty_chase"
    return None


def parse_match(match: dict, match_id: str, competition: str) -> tuple[dict, list[dict]]:
    """Turn one kept match into (match_row, list_of_ball_rows)."""
    info = match["info"]
    innings = [inn for inn in match["innings"] if not inn.get("super_over")]
    first, chase = innings[0], innings[1]

    chasing_team = chase["team"]
    bowling_team = first["team"]
    # The file's target already includes any revision; we read it, not recompute it.
    target = int(chase["target"]["runs"])
    # Label: did the chasing team win? Read from the final result only.
    label = int(info["outcome"]["winner"] == chasing_team)
    date = info["dates"][0]

    # Penalty runs awarded outside any delivery are stored per innings, e.g.
    # {"pre": 10} = the chase starts on 10 (India v Pakistan, women's WT20 2018).
    first_pen = first.get("penalty_runs", {})
    chase_pen = chase.get("penalty_runs", {})
    first_innings_runs = first_pen.get("pre", 0) + first_pen.get("post", 0) + sum(
        d["runs"]["total"] for over in first.get("overs", []) for d in over["deliveries"]
    )

    rows = []
    runs = chase_pen.get("pre", 0)   # state BEFORE the current delivery
    wickets = legal = 0
    ball_index = 0
    for over in chase["overs"]:
        for k, d in enumerate(over["deliveries"], start=1):
            out = wickets_on(d)
            rows.append({
                "match_id": match_id,
                "ball_index": ball_index,               # 0 = before the first ball
                "over": over["over"],                   # 0-based over number
                "delivery": d.get("actual_delivery", f"{over['over']}.{k}"),
                # ---- state before this delivery (what the model sees)
                "runs_so_far": runs,
                "wickets_lost": wickets,
                "legal_balls": legal,
                # ---- what happens on this delivery (used only for plots, never as a feature)
                "delivery_runs": d["runs"]["total"],
                "delivery_legal": int(is_legal(d)),
                "delivery_wickets": len(out),
                "player_out": out[0]["player_out"] if out else "",
                "batter": d["batter"],
                "bowler": d["bowler"],
            })
            # ---- update the state AFTER the delivery, for the next row
            runs += d["runs"]["total"]
            wickets += len(out)
            legal += int(is_legal(d))
            ball_index += 1

    match_row = {
        "match_id": match_id,
        "date": date,
        "year": int(date[:4]),
        "competition": competition,
        "season": str(info.get("season", "")),
        "venue": info.get("venue", ""),
        "chasing_team": chasing_team,
        "bowling_team": bowling_team,
        "target": target,
        "first_innings_runs": first_innings_runs,
        "chase_start_runs": chase_pen.get("pre", 0),   # penalty runs before ball 1
        "final_runs": runs + chase_pen.get("post", 0),
        "final_wickets": wickets,
        "final_legal_balls": legal,
        "n_deliveries": ball_index,
        "chase_won": label,
    }
    return match_row, rows


def parse_all(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    match_rows, ball_rows, skipped = [], [], []
    for competition in SOURCES:
        for path in sorted((raw_dir / competition).glob("*.json")):
            with open(path) as f:
                match = json.load(f)
            match_id = f"{competition}_{path.stem}"
            reason = skip_reason(match)
            if reason:
                skipped.append({"match_id": match_id, "reason": reason,
                                "date": match["info"]["dates"][0]})
                continue
            m, rows = parse_match(match, match_id, competition)
            # Data error guard: play cannot continue once the target is reached.
            # If the file records balls after that, its target or a ball's runs is
            # wrong and we cannot tell which, so we drop the match.
            # Same for a label that contradicts the final score (a winner short of
            # the target). checks.py caps how many matches this may drop, so a bug
            # in our own label code would fail loudly instead of hiding here.
            label_ok = (m["final_runs"] >= m["target"]) == bool(m["chase_won"])
            if any(r["runs_so_far"] >= m["target"] for r in rows) or not label_ok:
                skipped.append({"match_id": match_id, "reason": "inconsistent_scoring",
                                "date": match["info"]["dates"][0]})
                continue
            match_rows.append(m)
            ball_rows.extend(rows)

    matches = pd.DataFrame(match_rows).sort_values(["date", "match_id"]).reset_index(drop=True)
    balls = pd.DataFrame(ball_rows)
    # Attach match-level columns every row needs (target, label, date, competition).
    balls = balls.merge(
        matches[["match_id", "date", "year", "competition", "target", "chase_won"]],
        on="match_id", how="left",
    )
    # Derived state. balls_remaining is clipped at 0 because a few overs in the
    # data have 7 legal balls (umpire miscount, flagged 'miscounted_overs').
    balls["balls_remaining"] = (BALLS_PER_INNINGS - balls["legal_balls"]).clip(lower=0)
    balls["runs_needed"] = balls["target"] - balls["runs_so_far"]
    balls = balls.sort_values(["date", "match_id", "ball_index"]).reset_index(drop=True)
    return balls, matches, pd.DataFrame(skipped)


if __name__ == "__main__":
    balls, matches, skipped = parse_all()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    balls.to_csv(BALLS_CSV, index=False)
    matches.to_csv(MATCHES_CSV, index=False)
    skipped.to_csv(SKIPPED_CSV, index=False)
    print(f"kept {len(matches)} matches, skipped {len(skipped)}")
    print("skip reasons:", skipped["reason"].value_counts().to_dict())
    print(f"balls table: {len(balls):,} rows, {balls.shape[1]} columns")
    print(f"chase win rate (per match): {matches['chase_won'].mean():.3f}")
