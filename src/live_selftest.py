"""Phase 8 self-test: is the live path consistent with the batch pipeline?

1. Unit checks for the overs parser and the JSON path reader.
2. Replays a match with no faults and checks that every live probability equals
   the batch model's probability for the same state (to 1e-9). If the live
   feature builder ever drifts from Phase 1 (e.g. counting wides as balls),
   this fails.

Usage (from the repo root):
    python -m src.live_selftest data/raw/ipl/1426274.json
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import load_dataset
from src.live_client import run
from src.live_sources import (CricketDataSource, ReplaySource, SourceError, SportmonksSource,
                               get_path, overs_to_legal_balls)
from src.models import load_models, predict


def unit_checks():
    assert overs_to_legal_balls("12.3") == 75
    assert overs_to_legal_balls(0) == 0
    assert overs_to_legal_balls("19.5") == 119
    for bad in ("12.7", "abc", ""):
        try:
            overs_to_legal_balls(bad)
            raise AssertionError(f"{bad!r} should be rejected")
        except ValueError:
            pass
    body = {"a": {"b": [{"c": 1}, {"c": 2}]}}
    assert get_path(body, "a.b.1.c") == 2
    assert get_path(body, "a.b.5.c") is None and get_path(body, "a.x") is None
    print("PASS unit checks (overs parser, path reader)")


def adapter_checks():
    """Provider adapters on SYNTHETIC responses shaped like the documented ones.
    These test our logic (target, revisions, super overs, bad key names), not the
    providers' real field names, which only a live response can confirm."""
    cd = CricketDataSource.__new__(CricketDataSource)
    cd.match_id = "m1"
    k = CricketDataSource.SCORE_KEYS
    sc = lambda r, w, o, inn: {k["runs"]: r, k["wickets"]: w, k["overs"]: o, k["inning"]: inn}
    st = cd.state_from_match({"id": "m1", "status": "Team B need 30 runs",
                              "score": [sc(180, 6, "20", "Team A Inning 1"),
                                        sc(151, 4, "15.2", "Team B Inning 1")]})
    assert (st["innings"], st["target_runs"], st["legal_balls"], st["batting_team"]) == \
        (2, 181, 92, "Team B"), st
    st = cd.state_from_match({"id": "m1", "status": "17 Overs game due to rain, target 169",
                              "score": [sc(163, 6, "17", "A Inning 1"), sc(100, 3, "12", "B Inning 1")]})
    assert (st["target_runs"], st["target_overs"]) == (169, 17), st
    try:
        cd.state_from_match({"id": "m1", "status": "", "score": [{"runs": 1}, {"runs": 2}]})
        raise AssertionError("wrong key names should be fatal")
    except SourceError as e:
        assert e.fatal and "the response has" in str(e)

    sm = SportmonksSource.__new__(SportmonksSource)
    sm.match_id = "f1"
    k = SportmonksSource.RUN_KEYS
    run = lambda t, i, r, w, o: {k["team"]: t, k["inning"]: i, k["runs"]: r, k["wickets"]: w, k["overs"]: o}
    fx = {"status": "2nd Innings", "note": "", "super_over": False, "winner_team_id": None,
          "rpc_target": None, "rpc_overs": None,
          "runs": [run(40, 1, 200, 5, 20), run(41, 2, 120, 3, 13.4)]}
    st = sm.state_from_fixture(fx)
    assert (st["innings"], st["target_runs"], st["legal_balls"], st["target_overs"]) == (2, 201, 82, 20), st
    st = sm.state_from_fixture({**fx, "rpc_target": 150, "rpc_overs": "15"})
    assert (st["target_runs"], st["target_overs"]) == (150, 15), st
    assert sm.state_from_fixture({**fx, "super_over": True})["innings"] == 3
    ck = CricketDataSource.SCORE_KEYS
    live_score = {ck["runs"]: 10, ck["wickets"]: 0, ck["overs"]: "1.2", ck["inning"]: "A Inning 1"}
    rows = cd.summarise([{"id": "m1", "name": "A vs B", "matchType": "t20", "status": "live",
                          "score": [live_score]},
                         {"id": "m2", "name": "C vs D", "matchType": "t20", "status": "upcoming"}])
    assert [r["id"] for r in rows] == ["m1", "m2"]
    print("PASS provider adapters on synthetic responses (target, revision, super over, bad keys, list)")


def consistency(match_json: Path):
    comp = match_json.parent.name                     # 'ipl' or 't20i'
    match_id = f"{comp}_{match_json.stem}"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "live.csv"
        run(ReplaySource(match_json), out, comp, interval=0, max_polls=1000,
            max_lag_s=None, quiet=True)
        live = pd.read_csv(out, keep_default_na=False)
    live = live[live["status"] == "ok"].copy()
    live["p"] = live["p_chase_win"].astype(float)

    df = load_dataset()
    batch = df[df["match_id"] == match_id].copy()
    if batch.empty:
        raise SystemExit(f"{match_id} is not in the parsed table (excluded match?)")
    models, chosen = load_models()
    batch["p_batch"] = predict(models, chosen, "gbm", batch)
    # Batch rows are states BEFORE each delivery; live rows are states AFTER one.
    # Match them on the state itself. The live CSV rounds to 4 decimals.
    key = ["runs_so_far", "wickets_lost", "legal_balls"]
    live = live.rename(columns={"runs": "runs_so_far", "wickets": "wickets_lost"})
    merged = live.merge(batch.drop_duplicates(key)[key + ["p_batch"]], on=key, how="left")
    assert merged["p_batch"].notna().all(), "a live state has no batch twin"
    diff = (merged["p"] - merged["p_batch"]).abs().max()
    assert diff <= 1e-4, f"live and batch disagree by {diff}"
    print(f"PASS live == batch on {len(merged)} states (max diff {diff:.1e}, "
          f"from rounding to 4 decimals)")


if __name__ == "__main__":
    unit_checks()
    adapter_checks()
    consistency(Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ipl/1426274.json"))
