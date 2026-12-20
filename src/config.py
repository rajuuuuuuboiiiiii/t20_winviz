"""Every fixed decision of the project lives here, so it is written down once.

If you change a choice (for example the split years), change it here and re-run
the pipeline. Nothing else in the code hard-codes these values.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
REPORTS_DIR = ROOT / "reports"

BALLS_CSV = PROCESSED_DIR / "balls.csv.gz"      # one row per delivery of a chase
MATCHES_CSV = PROCESSED_DIR / "matches.csv"     # one row per kept match
SKIPPED_CSV = PROCESSED_DIR / "skipped.csv"     # every excluded match and why

# ---------------------------------------------------------------- data sources
# Cricsheet zips, JSON format (data_version 1.3.0): every IPL season since 2008,
# and every men's and women's T20 international Cricsheet has. The key is the
# competition name used everywhere else (folder, match_id prefix, features).
SOURCES = {
    "ipl": "https://cricsheet.org/downloads/ipl_json.zip",
    "t20i": "https://cricsheet.org/downloads/t20s_male_json.zip",
    "t20i_women": "https://cricsheet.org/downloads/t20s_female_json.zip",
}

# ---------------------------------------------------------------- edge-case choices (Prompt 1.2)
# These are defaults. DECISIONS.md explains each one and the option not taken.
BALLS_PER_INNINGS = 120          # 20 overs x 6 legal balls
EXCLUDE_NO_RESULT = True         # no winner -> no label
EXCLUDE_TIES = True              # includes ties settled by super over or bowl-out
EXCLUDE_DLS = True               # any outcome with a 'method' (D/L, Awarded)
REQUIRE_FULL_20_OVER_TARGET = True  # drop reduced-overs chases (target overs != 20)
# Dismissals that do NOT count as a wicket lost: the batter left the field but
# was not out and may come back.
NOT_A_WICKET = {"retired hurt", "retired not out"}

# ---------------------------------------------------------------- split (by date, never random)
TRAIN_LAST_YEAR = 2023           # train: matches up to and including 2023
VALID_YEAR = 2024                # validation: 2024 (used for tuning and model choice)
TEST_FIRST_YEAR = 2025           # test: 2025 onward, scored ONCE at the end

# ---------------------------------------------------------------- features
BASE_FEATURES = [
    "runs_needed",      # target - runs scored so far
    "balls_remaining",  # 120 - legal balls bowled so far
    "wickets_lost",     # dismissals so far (retired hurt not counted)
    "rrr",              # required run rate, runs per over
    "crr",              # current run rate, runs per over
]
# Candidates tested on top of the base set in train.py (Prompt 3.1).
EXTRA_FEATURES = {
    "target": ["target"],     # first-innings score + 1: a proxy for pitch/era
    "competition": ["is_ipl", "is_women"],  # IPL / men's T20I / women's T20I
}
LABEL = "chase_won"

RANDOM_STATE = 42
