#!/usr/bin/env bash
# Rebuild everything from scratch on VALIDATION only. Takes about 10 minutes.
# The test set is NOT scored here: do that once, by hand, after Prompt 5.4:
#   python -m src.evaluate --split test
set -euo pipefail
cd "$(dirname "$0")"
python -m src.download
python -m src.parse
python -m src.checks
python -m src.features
python -m src.eda
python -m src.train
python -m src.evaluate --split valid
python -m src.importance
python -m src.curves --split valid --match-id ipl_1426274
python -m src.bootstrap --split valid --match-id ipl_1426274 --n 200
