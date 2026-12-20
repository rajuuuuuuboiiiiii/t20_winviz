# T20 win probability, ball by ball

Predicts the chance that the chasing side wins a T20 match after every ball of the second innings, from runs needed, balls remaining, wickets lost, run rates and the competition. A logistic-regression baseline is compared with gradient boosting on a season-based split, using log loss, Brier score and calibration.

> **Status:** pipeline complete, scored on the validation season (2024). Test seasons (2025–26) not yet scored.
> The sections marked *(to write)* are for the author to write in their own words (Phase 7).

## Results (validation season 2024, 962 matches, 103,087 balls)

| Model | Log loss | Brier |
|---|---|---|
| Always predict the training chase rate (0.479) | 0.689 | 0.248 |
| Logistic regression | 0.330 | 0.106 |
| Gradient boosting (monotonic) | **0.311** | **0.101** |

Log loss by competition (same models):

| Competition | Matches | Logistic | Boosting |
|---|---|---|---|
| IPL | 70 | 0.392 | 0.383 |
| Men's T20I | 563 | 0.344 | 0.327 |
| Women's T20I | 329 | 0.291 | 0.268 |

Women's T20Is score lowest (easiest) because many are lopsided games between nations of very different strength. The pooled number is an average over three different difficulty levels, so quote the per-competition rows.

Test results go here after the one-shot test run: `reports/metrics_test.csv`.

![Calibration on validation](reports/figures/calibration_valid.png)
![Example curve with bootstrap band](reports/figures/curve_ipl_1426274_band.png)

## What the project shows *(to write)*
One paragraph: the question, the answer, and the single most interesting finding.

## How it works *(to write)*
Data, the one-row-per-delivery table, features, the time split, the two models. Link `DECISIONS.md`.

## Limitations *(to write, Prompt 7.2)*

## Reproduce

Requires Python 3.11+ (built with 3.13).

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
./run_all.sh
```

`run_all.sh` downloads the data, parses it, runs the 9 sanity checks, trains, and evaluates on **validation only**. It takes about 20 minutes. Score the test seasons once, by hand:

```bash
python -m src.evaluate --split test
```

## Repo layout

| Path | Purpose |
|---|---|
| `src/config.py` | every fixed choice: paths, edge cases, split years, features |
| `src/download.py` | fetch Cricsheet zips into `data/raw/` |
| `src/parse.py` | JSON to one row per delivery (`data/processed/balls.csv.gz`) |
| `src/checks.py` | 9 assertions on the parsed table |
| `src/features.py` | run rates, `is_ipl`, `is_women`, the season split |
| `src/eda.py` | exploratory plots (train seasons only) |
| `src/metrics.py` | the single scoring function used for every model |
| `src/train.py` | logistic baseline, boosting grid, early stopping by season |
| `src/evaluate.py` | metrics and calibration plot; one-shot test guard |
| `src/importance.py` | permutation importance, single and grouped |
| `src/curves.py` | win-probability curve and "why it moved" bars |
| `src/bootstrap.py` | match-level bootstrap band for one curve |
| `src/live_client.py` | Phase 8: poll a live feed, predict, append to `reports/live/*.csv` |
| `src/live_sources.py` | Phase 8: replay source (offline) and mapping-driven HTTP source |
| `src/live_plot.py` | Phase 8: redraw the live curve, optionally every N seconds |
| `src/mock_api.py`, `src/live_selftest.py` | Phase 8: local fake API and live-vs-batch consistency test |
| `config/live_mapping_mock.json` | where each field lives in an API response; copy one per provider |
| `docs/phase8_live.md` | Phase 8 status, provider checklist, failure modes |
| `docs/first_live_run.md` | step-by-step plan for the first real live match |
| `DECISIONS.md` | every choice, the option not taken, and why |
| `docs/walkthrough.md` | file-by-file explanation, written for interview prep |
| `reports/` | metrics CSVs, text summaries, figures |

## Live demo (Phase 8)

Built and tested offline against a replayed match and a local mock API; not yet connected to a real provider. See `docs/phase8_live.md`.

![Live replay with injected feed faults](reports/figures/live_1426274_replay_faults.png)

## Data and licence

Ball-by-ball data from [Cricsheet](https://cricsheet.org): IPL (2008–2026) and men's and women's T20 internationals, downloaded 19–20 Dec 2026, used under the Open Data Commons Attribution License (ODC-By). The data is not stored in this repository; `src/download.py` fetches it.
