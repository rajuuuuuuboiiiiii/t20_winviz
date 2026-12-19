# Decisions log

Every choice that changes the numbers, the option not taken, and why. The values live in `src/config.py`.
**These are defaults I (Claude) picked so the pipeline runs end to end. Prompt 1.2 says the choices are yours.** Read each one, keep it or change it in `config.py`, and be ready to defend it. Re-run `./run_all.sh` after any change.

## Data

| Decision | Chosen | Option not taken | Trade-off |
|---|---|---|---|
| Sources | IPL + men's T20Is from Cricsheet (JSON 1.3.0) | IPL only | More data and more years, but T20Is include very lopsided associate-nation games that are easy to predict and flatter the metrics. The metrics are reported per competition for this reason. |
| No result (92 matches) | Drop | Keep with label 0 | With no winner there is no label. Calling it a loss would be invented data. |
| Ties (54, incl. super-over and bowl-out deciders) | Drop | Label by super-over winner | The model predicts the 20-over chase. A super over is a different game. Dropping ~1% of matches costs little. |
| DLS / awarded (152) | Drop any outcome with a `method` | Keep and use the revised target and overs | The features assume 120 balls and an unrevised target. Mixing in DLS states would need `balls_available` as a feature. Cost: we lose rain-affected games, which may be specific venues and seasons. |
| Reduced-overs chases (108) | Drop when `target.overs != 20` | Keep and scale balls | Same reason as DLS. Note that `info.overs` is wrong (says 50) in 11 T20I files, so we read overs from the target, not from `info`. |
| Wides and no-balls | Not legal balls: they don't reduce `balls_remaining`, but their runs count | Count every delivery as a ball | Matches the Laws: a wide or no-ball is re-bowled. Counting them would make an over 7-8 "balls". |
| Rows | One row per delivery, holding the state **before** that delivery. Includes the 0/0 state. Excludes the state after the final ball. | One row per legal ball, or include final states | After the last ball the result is known (runs_needed ≤ 0 or 10 wickets or 0 balls). Those rows are trivially easy and would inflate every metric. |
| Retired hurt / retired not out (85 across all innings in the files) | Not a wicket | Count as a wicket | The batter is not out and may return. "Retired out" (29) is a dismissal and is counted. |
| 7-ball overs (`miscounted_overs`, 58 innings) | Keep; clip `balls_remaining` at 0; divide by at least 1 ball | Drop those matches | It affects 4 rows out of 496,793. |
| Target | Read `innings[1].target.runs` from the file | Recompute as first-innings runs + 1 | The file already carries corrections. Check 8 confirms the two agree in all but 1 match. |

## Split (by date, never random)

| Split | Years | Matches | Rows | Row-level chase win rate |
|---|---|---|---|---|
| train | ≤ 2023 | 2,732 | 307,801 | 0.491 |
| valid | 2024 | 633 | 67,490 | 0.438 |
| test | 2025–2026 | 1,135 | 121,502 | 0.477 |

Why by year: the model will be used on future matches, and scoring has drifted upward (IPL first-innings average ~160 in 2021 to ~196 in 2026). A random split would put rows of one match in train and test (leakage) and hide the drift. A whole match always stays in one split; `features.load_dataset()` asserts it.

Option not taken: train through 2022, valid 2023, test 2024–26. That gives a larger test set but a smaller train set, and less recent training data.

## Features

`runs_needed, balls_remaining, wickets_lost, rrr, crr, is_ipl`

- `rrr = 6 * runs_needed / max(balls_remaining, 1)`, `crr = 6 * runs_so_far / balls_bowled` (0 before the first ball).
- `crr` is a function of `runs_needed`, `balls_remaining` and the target, so it's partly redundant. It stays because removing it costs 0.023 validation log loss (0.332 → 0.355). Holding the other two fixed, it carries "how strong is the batting and the pitch today".
- `target` was tested and **hurt** gradient boosting (0.343 → 0.348). Our reading: target levels drifted, so a 200 target meant something different in 2015 than in 2024.
- `is_ipl` was added **after** looking at validation calibration (IPL and T20I chasers in the middle range behaved in opposite directions). It improved validation log loss for both models. Choosing a feature after looking at validation uses up some of validation's honesty: the test years are the real check.
- The `delivery_*`, `player_out`, `batter`, `bowler` columns describe the current ball. They are used only for plots and **must never be features**: they leak what happens next.

## Models

- **Logistic regression**: `StandardScaler` + `LogisticRegression(max_iter=2000)`, default C=1. C was not tuned: with 300k rows, regularisation strength barely matters.
- **Gradient boosting**: scikit-learn `HistGradientBoostingClassifier` (it ships with scikit-learn, so no new library). learning_rate 0.1. Grid: `max_leaf_nodes` {15, 31, 63} × `min_samples_leaf` {50, 500} × `l2_regularization` {0, 1}, on each feature set. The number of trees is picked by early stopping on the **validation year** using `staged_predict_proba`, not with sklearn's built-in `early_stopping`, which holds out a *random* 10% of rows. Within each feature set, every grid point fell within 0.005 log loss of every other, so tuning barely matters here.
- **Monotonic constraints** (win probability can't rise with runs_needed, wickets_lost or rrr, and can't fall with balls_remaining): kept, because they cost under 0.001 log loss and stop the curve from claiming that losing a wicket helped.
- Chosen: 15 leaves, min_samples_leaf 50, l2 1.0, 183 trees, monotonic.

## Evaluation

- Log loss (primary), Brier score, base-rate log loss (always predict the train rate 0.491), and a calibration plot with 10 equal-width bins and counts.
- A match-weighted log loss is also reported (each row weighted 1/rows-in-match), because lost chases contribute more rows than won ones.
- Test: scored **once**. `src/evaluate.py --split test` writes `reports/TEST_SCORED` and refuses a second run without `--force`.
