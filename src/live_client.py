"""Phase 8.3: poll a live source, predict the chase win probability, append to a CSV.

Usage (from the repo root):
    # Offline replay of a real match, with the five Prompt 8.4 failures injected:
    python -m src.live_client --replay data/raw/ipl/1426274.json --competition ipl \
        --faults gap,stale,wicket_lag,revised
    # A real tied match that went to a super over:
    python -m src.live_client --replay data/raw/ipl/1216517.json --competition ipl

    # A real provider (key in an environment variable, never in git):
    export SPORTMONKS_API_TOKEN=...   # or CRICKETDATA_API_KEY=...
    python -m src.live_client --provider sportmonks --match-id <fixture id> \
        --competition ipl --interval 30 --max-polls 300

    # Any HTTP API described by a mapping file (here: the local mock API):
    export MOCK_API_KEY=demo
    python -m src.live_client --mapping config/live_mapping_mock.json \
        --match-id 1426274 --competition ipl --interval 1

Output: reports/live/<match_id>.csv, one row per new state. Columns include
p_chase_win (blank when the model must not be used), status and warnings.
The client prints a clear message and keeps going on network errors, rate
limits and missing fields; it stops on a bad API key, a finished match, a super
over, or after --max-polls polls.
"""
import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import BALLS_PER_INNINGS, REPORTS_DIR
from src.features import add_features
from src.live_sources import (CricketDataSource, MappedJsonSource, ReplaySource,
                               SourceError, SportmonksSource)
from src.models import load_models, predict

LIVE_DIR = REPORTS_DIR / "live"
COLUMNS = ["polled_at", "provider_time", "match_id", "innings", "batting_team",
           "target_runs", "target_overs", "runs", "wickets", "legal_balls", "overs",
           "runs_needed", "balls_remaining", "p_chase_win", "status", "warnings", "note"]
MAX_CONSECUTIVE_FAILURES = 10


def parse_time(text):
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def transition_warnings(prev: dict | None, cur: dict, max_lag_s: float | None) -> list[str]:
    """Prompt 8.4 checks: compare this state with the previous one."""
    w = []
    t_cur = parse_time(cur.get("provider_time"))
    if max_lag_s is not None and t_cur is not None:
        lag = (datetime.now(timezone.utc) - t_cur).total_seconds()
        if lag > max_lag_s:
            w.append(f"late data: state is {lag:.0f}s old")
    if prev is None:
        return w
    t_prev = parse_time(prev.get("provider_time"))
    if t_cur and t_prev and t_cur < t_prev:
        w.append(f"stale data: provider time went back {(t_prev - t_cur).total_seconds():.0f}s")
    if cur["target_runs"] != prev["target_runs"] or cur.get("target_overs") != prev.get("target_overs"):
        w.append(f"target changed {prev['target_runs']}/{prev.get('target_overs')} ov -> "
                 f"{cur['target_runs']}/{cur.get('target_overs')} ov")
    d_balls = cur["legal_balls"] - prev["legal_balls"]
    if d_balls < 0:
        w.append(f"ball count went back by {-d_balls} (provider correction)")
    elif d_balls > 1:
        w.append(f"{d_balls - 1} legal ball(s) not seen between polls")
    if cur["runs"] < prev["runs"]:
        w.append(f"runs went down {prev['runs']} -> {cur['runs']} (correction)")
    if cur["wickets"] < prev["wickets"]:
        w.append(f"wickets went down {prev['wickets']} -> {cur['wickets']} (correction)")
    elif cur["wickets"] > prev["wickets"] and d_balls == 0:
        w.append("wicket with no new legal ball: a late wicket, or one off a wide/no-ball")
    return w


def evaluate_state(state, prev, models, chosen, competition, max_lag_s):
    """Turn one LiveState into a CSV row. Returns (row, stop, is_new)."""
    row = {c: "" for c in COLUMNS}
    row.update({k: state.get(k, "") for k in COLUMNS if k in state})
    row["polled_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lb = state["legal_balls"]
    row["overs"] = f"{lb // 6}.{lb % 6}"

    if state["innings"] >= 3:
        row.update(status="super_over", warnings="super over: the model only knows the 20-over chase")
        return row, True, True
    if state["innings"] == 1:
        row["status"] = "first_innings"
        return row, False, prev is None or state["runs"] != prev.get("runs")

    # Balls available: 120, or fewer if the chase was shortened (rain / DLS).
    cap = 6 * state["target_overs"] if state.get("target_overs") else BALLS_PER_INNINGS
    # Impossible values: report, never predict.
    if not (0 <= state["wickets"] <= 10 and 0 <= lb <= cap + 6
            and state["runs"] >= 0 and state["target_runs"] > 0):
        row.update(status="invalid", warnings=f"impossible state {state}")
        return row, False, True

    warnings = transition_warnings(prev, state, max_lag_s)
    same = prev is not None and all(state[k] == prev[k] for k in
                                    ("runs", "wickets", "legal_balls", "target_runs"))
    balls_remaining = max(cap - lb, 0)
    runs_needed = state["target_runs"] - state["runs"]
    row.update(runs_needed=runs_needed, balls_remaining=balls_remaining,
               warnings="; ".join(warnings))

    # Decided chases: the result is known, no model needed.
    if runs_needed <= 0:
        row.update(status="chase_won", p_chase_win=1.0)
        return row, True, True
    if state["wickets"] >= 10 or balls_remaining == 0:
        if runs_needed == 1:
            # Scores level: a tie, not a loss. A super over may follow, so keep
            # polling unless the provider says the match is complete.
            row.update(status="tie", warnings="; ".join(warnings + ["scores level"]))
            return row, bool(state.get("complete")), not same
        row.update(status="chase_lost", p_chase_win=0.0)
        return row, True, True
    if state.get("complete"):
        row.update(status="complete")
        return row, True, True

    # Revised target (rain / DLS): the model was trained on full 20-over chases only.
    if state.get("target_overs") not in (None, 20):
        row.update(status="revised_target")
        row["warnings"] = "; ".join(warnings + ["revised target: prediction withheld"])
        return row, False, not same or bool(warnings)

    if same and not warnings:
        return row, False, False    # nothing new since the last poll

    features = add_features(pd.DataFrame([{
        "runs_needed": runs_needed, "balls_remaining": balls_remaining,
        "wickets_lost": state["wickets"], "runs_so_far": state["runs"],
        "competition": competition}]))
    row.update(status="ok", p_chase_win=round(float(predict(models, chosen, "gbm", features)[0]), 4))
    return row, False, True


def run(source, out_path: Path, competition: str, interval: float, max_polls: int,
        max_lag_s: float | None, quiet: bool = False):
    models, chosen = load_models()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    prev, failures, written = None, 0, 0
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for poll in range(1, max_polls + 1):
            try:
                state = source.fetch()
                failures = 0
            except SourceError as e:
                failures += 1
                print(f"[poll {poll}] {e}")
                if e.fatal or failures >= MAX_CONSECUTIVE_FAILURES:
                    print("stopping: " + ("cannot recover" if e.fatal else
                                          f"{failures} failures in a row"))
                    break
                time.sleep(e.retry_after if e.retry_after is not None else interval)
                continue

            row, stop, is_new = evaluate_state(state, prev, models, chosen, competition, max_lag_s)
            if is_new:
                writer.writerow(row)
                f.flush()             # so live_plot can read it while we run
                written += 1
                if not quiet or row["warnings"] or stop:
                    p = row["p_chase_win"]
                    print(f"[{row['overs']:>5} ov] {row['runs']}/{row['wickets']} "
                          f"need {row['runs_needed']} | "
                          f"p={p if p != '' else '  -  '} | {row['status']}"
                          + (f" | WARN {row['warnings']}" if row["warnings"] else ""))
            if state["innings"] == 2 and row["status"] not in ("invalid", "super_over"):
                prev = state
            if stop:
                print(f"stopping: {row['status']}")
                break
            time.sleep(interval)
        else:
            print(f"stopping: reached --max-polls {max_polls}")
    print(f"{written} rows written to {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required="--list" not in sys.argv)
    src.add_argument("--replay", help="Cricsheet JSON file to replay as a live feed")
    src.add_argument("--mapping", help="mapping JSON for an HTTP API (see config/)")
    src.add_argument("--provider", choices=["cricketdata", "sportmonks"],
                     help="built-in adapter; key from CRICKETDATA_API_KEY / SPORTMONKS_API_TOKEN")
    ap.add_argument("--match-id", help="provider's match id (with --mapping)")
    ap.add_argument("--competition", choices=["ipl", "t20i", "t20i_women"],
                    required="--list" not in sys.argv,
                    help="sets the model's is_ipl / is_women inputs")
    ap.add_argument("--faults", default="", help=f"replay only: {','.join(ReplaySource.FAULTS)}")
    ap.add_argument("--interval", type=float, default=None,
                    help="seconds between polls (default: 0 for replay, 30 for an API)")
    ap.add_argument("--max-polls", type=int, default=2000)
    ap.add_argument("--max-lag", type=float, default=None,
                    help="warn when provider_time is more than this many seconds old")
    ap.add_argument("--out", help="CSV path (default reports/live/<match_id>.csv)")
    ap.add_argument("--quiet", action="store_true", help="print only warnings and the end")
    ap.add_argument("--list", action="store_true",
                    help="with --provider cricketdata: list current matches (1 API call) and "
                         "check the score key names, then exit")
    args = ap.parse_args()

    if args.list:
        if args.provider != "cricketdata":
            ap.error("--list works with --provider cricketdata")
        try:
            rows = CricketDataSource("none").list_matches()
        except SourceError as e:
            raise SystemExit(f"cannot list: {e}")
        for r in rows:
            print(f"{r['id']}  [{r['type']}]  {r['name']}  |  {r['status']}")
        return

    try:
        if args.replay:
            source = ReplaySource(args.replay, [x for x in args.faults.split(",") if x])
            match_id, interval = source.match_id, args.interval if args.interval is not None else 0
        else:
            if not args.match_id:
                ap.error("--match-id is required with --mapping or --provider")
            if args.provider == "cricketdata":
                source = CricketDataSource(args.match_id)
            elif args.provider == "sportmonks":
                source = SportmonksSource(args.match_id)
            else:
                source = MappedJsonSource(args.mapping, args.match_id)
            match_id, interval = args.match_id, args.interval if args.interval is not None else 30
    except (SourceError, ValueError, FileNotFoundError) as e:
        raise SystemExit(f"cannot start: {e}")
    out = Path(args.out) if args.out else LIVE_DIR / f"{match_id}.csv"
    run(source, out, args.competition, interval, args.max_polls, args.max_lag, args.quiet)


if __name__ == "__main__":
    main()
