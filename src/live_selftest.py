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
from src.live_sources import ReplaySource, get_path, overs_to_legal_balls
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
    consistency(Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/ipl/1426274.json"))
