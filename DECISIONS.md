# Decisions log

Every choice that changes the numbers, the option not taken, and why. The values live in `src/config.py`.
**These are defaults I (Claude) picked so the pipeline runs end to end. Prompt 1.2 says the choices are yours.** Read each one, keep it or change it in `config.py`, and be ready to defend it. Re-run `./run_all.sh` after any change.

## Data

| Decision | Chosen | Option not taken | Trade-off |
|---|---|---|---|
| Sources | IPL (2008–2026) + men's T20Is + women's T20Is from Cricsheet (JSON 1.3.0), one pooled model with `is_ipl` and `is_women` flags | IPL only; or men only; or a separate model per competition | More data and more years, but T20Is (women's especially) include very lopsided games between nations of very different strength. They are easy to predict and flatter the pooled metrics, so metrics are reported per competition. Pooling was tested on the 633 men's validation matches: a men-only model and the pooled model differ by +0.0005 log loss (pooled worse), match-bootstrap 95% interval −0.0015 to +0.0024. So women's data neither helps nor hurts the men's predictions measurably; it is kept so one model covers all three. |
| No result (129 matches) | Drop | Keep with label 0 | With no winner there is no label. Calling it a loss would be invented data. |
| Ties (67, incl. super-over and bowl-out deciders) | Drop | Label by super-over winner | The model predicts the 20-over chase. A super over is a different game. Dropping ~1% of matches costs little. |
| DLS / awarded (222) | Drop any outcome with a `method` | Keep and use the revised target and overs | The features assume 120 balls and an unrevised target. Mixing in DLS states would need `balls_available` as a feature. Cost: we lose rain-affected games, which may be specific venues and seasons. |
| Reduced-overs chases (162) | Drop when `target.overs != 20` | Keep and scale balls | Same reason as DLS. Note that `info.overs` is wrong (says 50) in 18 T20I files (11 men's, 7 women's), so we read overs from the target, not from `info`. |
| No second innings / empty chase (26) | Drop | — | Nothing to predict. |
| Wides and no-balls | Not legal balls: they don't reduce `balls_remaining`, but their runs count | Count every delivery as a ball | Matches the Laws: a wide or no-ball is re-bowled. Counting them would make an over 7-8 "balls". |
| Rows | One row per delivery, holding the state **before** that delivery. Includes the 0/0 state. Excludes the state after the final ball. | One row per legal ball, or include final states | After the last ball the result is known (runs_needed ≤ 0 or 10 wickets or 0 balls). Those rows are trivially easy and would inflate every metric. |
| Retired hurt / retired not out (131 across all innings in the files) | Not a wicket | Count as a wicket | The batter is not out and may return. "Retired out" (63) is a dismissal and is counted. |
| 7-ball overs (`miscounted_overs`, 128 innings) | Keep; clip `balls_remaining` at 0; divide by at least 1 ball | Drop those matches | It affects 11 rows out of 719,465. |
| Target | Read `innings[1].target.runs` from the file | Recompute as first-innings runs + 1 | The file already carries corrections. Check 8 confirms the two agree in all but 3 matches (0.05%). |
| Innings penalty runs (4 innings, e.g. India v Pakistan women 2018 started the chase on 10/0) | Count `penalty_runs.pre` as runs before the first ball and `post` in the final score | Ignore them | Found by check 7 when women's data was added: the chase looked 10 runs short of a target it had reached. Ignoring them was a real parser bug, also fixed in the live replay. |
| Inconsistent files (3 matches: balls recorded after the target was reached, or a winner whose score never reached the target) | Drop (`inconsistent_scoring` in `skipped.csv`) | Patch them by hand | They are data errors (Uganda v Tanzania 2022, PNG v Thailand 2026, Nigeria v Botswana women's T20Is). Check 9 fails if these silent drops ever exceed 0.1% of matches. |

## Split (by date, never random)

| Split | Years | Matches | Rows | Row-level chase win rate |
|---|---|---|---|---|
| train | ≤ 2023 | 3,675 (977 IPL, 1,755 men's T20I, 943 women's T20I) | 407,815 | 0.479 |
| valid | 2024 | 962 (70, 563, 329) | 103,087 | 0.436 |
| test | 2025–2026 | 1,939 (138, 997, 804) | 208,563 | 0.444 |

Women's T20Is are a larger share of valid and test (34%, 41%) than of train (26%), because the number of women's T20Is grew fast after 2018. Since women's games score as the easiest, the pooled validation and test numbers look better than train-era games would. Another reason to quote per-competition rows.

Why by year: the model will be used on future matches, and scoring has drifted upward (IPL first-innings average ~160 in 2021 to ~196 in 2026). A random split would put rows of one match in train and test (leakage) and hide the drift. A whole match always stays in one split; `features.load_dataset()` asserts it.

Option not taken: train through 2022, valid 2023, test 2024–26. That gives a larger test set but a smaller train set, and less recent training data.

## Features

`runs_needed, balls_remaining, wickets_lost, rrr, crr, is_ipl, is_women`

- `rrr = 6 * runs_needed / max(balls_remaining, 1)`, `crr = 6 * runs_so_far / balls_bowled` (0 before the first ball).
- `crr` is a function of `runs_needed`, `balls_remaining` and the target, so it's partly redundant. It stays because removing it cost 0.023 validation log loss (0.332 → 0.355) on the men's-only data. Not re-measured after adding women's games. Holding the other two fixed, it carries "how strong is the batting and the pitch today".
- `target` was tested and **hurt** gradient boosting (0.324 → 0.329, best of each grid). Our reading: target levels drifted, so a 200 target meant something different in 2015 than in 2024.
- `is_ipl` was added **after** looking at validation calibration (IPL and T20I chasers in the middle range behaved in opposite directions). It improved validation log loss for both models. Choosing a feature after looking at validation uses up some of validation's honesty: the test years are the real check.
- `is_women` was added together with the women's data, before any results were seen. Holding the match state fixed, women's chases succeed less often (logistic odds ratio 0.60 per train SD). Women's first-innings scores are lower, so the same runs needed is a bigger ask.
- The `delivery_*`, `player_out`, `batter`, `bowler` columns describe the current ball. They are used only for plots and **must never be features**: they leak what happens next.

## Models

- **Logistic regression**: `StandardScaler` + `LogisticRegression(max_iter=2000)`, default C=1. C was not tuned: with 300k rows, regularisation strength barely matters.
- **Gradient boosting**: scikit-learn `HistGradientBoostingClassifier` (it ships with scikit-learn, so no new library). learning_rate 0.1. Grid: `max_leaf_nodes` {15, 31, 63} × `min_samples_leaf` {50, 500} × `l2_regularization` {0, 1}, on each feature set. The number of trees is picked by early stopping on the **validation year** using `staged_predict_proba`, not with sklearn's built-in `early_stopping`, which holds out a *random* 10% of rows. Within each feature set, every grid point fell within 0.0025 log loss of every other, so tuning barely matters here.
- **Monotonic constraints**: win probability can't rise with runs_needed, wickets_lost or rrr, and can't fall with balls_remaining or crr. **Always on.** History, because it was decided partly after seeing results:
  1. The first rule was "keep the constrained model unless it is > 0.001 log loss worse", with crr unconstrained. On men's data it cost < 0.001 and was kept.
  2. After women's data was added it cost 0.0013 and the rule dropped it. The unconstrained model then raised the chase probability after a **wicket** in 4.9% of validation states (worst +35 points) and after needing **4 more runs** in 6.2% (worst +43 points).
  3. Even the constrained model had a hole: crr was free, and with the target fixed, scoring more runs raises crr. RCB on 22/0 after 2 overs got 25%, on 30/0 only 18%. So "more runs hurts" was possible.
  4. Fix: crr constrained to +1 and the constraints made a requirement. Validation log loss 0.3110 (vs 0.3117 with crr free, 0.3104 fully unconstrained), zero violations of either kind, and the bootstrap band (see walkthrough) fell from a median 30 points to 16. The 0.0006 cost is inside the original 0.001 rule anyway, but the sign of crr was chosen after seeing the violation: **disclosed as validation overuse**.
- Chosen: base + competition flags, 15 leaves, min_samples_leaf 50, l2 1.0, 250 trees, monotonic (crr +1).

## Evaluation

- Log loss (primary), Brier score, base-rate log loss (always predict the train rate 0.479), and a calibration plot with 10 equal-width bins and counts.
- A match-weighted log loss is also reported (each row weighted 1/rows-in-match), because lost chases contribute more rows than won ones.
- Test: scored **once**. `src/evaluate.py --split test` writes `reports/TEST_SCORED` and refuses a second run without `--force`.
