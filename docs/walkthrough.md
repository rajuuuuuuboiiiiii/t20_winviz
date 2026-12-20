# Walkthrough: what every file does, and why

Read this next to the code. Each section covers what the blocks do, why I chose them over the alternatives, and what could go wrong. Terms are **bold** and defined the first time they appear. All numbers are from the 19–20 Dec 2026 Cricsheet download (IPL 2008–2026, men's and women's T20Is), on the **validation** year (2024). The test years (2025–26) have not been scored yet; that is your job, once, after Prompt 5.4.

---

## Part 0: the four ideas you need first (Prompt 0.3)

**Class probability.** The model doesn't output "win" or "lose". It outputs a number between 0 and 1: its estimate of how often the chasing side wins from this exact situation. Cricket: "needing 40 off 24 with 7 wickets in hand, chasers win about 45% of the time." That 0.45 is a class probability. Win probability is the whole product, so the model must output probabilities we can trust, not just pick the right side.

**Logistic regression.** It adds up the features with weights (**coefficients**) to get a score z = b0 + b1·runs_needed + b2·wickets_lost + ..., then squashes z into (0, 1) with the **sigmoid** 1 / (1 + e^(−z)). Training finds the weights that make the observed results most likely. Cricket: a negative weight on wickets_lost means each wicket pushes the score down, and so the probability. Its limit is that the score is a straight-line sum, so it can't natively learn "a wicket matters much more at 15 overs than at 2 overs" unless you build that feature yourself.

**Train / validation / test split.** You fit on one part of the data (**train**), make choices such as features and settings on a second part (**validation**), and report the final number on a third part you never touched (**test**). Cricket: learn from 2008–2023, choose settings on 2024, report on 2025–26. That copies real use, where you train on the past and predict the future. A **random** split would put ball 37 of a match in train and ball 38 of the same match in test. Those two rows are nearly identical and share one label, so the model would look much better than it really is. That problem is called **leakage**: information from the evaluation data getting into training.

**Log loss.** For each row, the penalty is −log(p) if the chaser won and −log(1−p) if they lost, where p is the predicted chase win probability. Then you average. Being confident and right costs almost nothing, and being confident and wrong costs a lot. Cricket: predicting 0.95 for a team that then loses costs −log(0.05) = 3.0, while predicting 0.6 and losing costs only 0.92. A model that always says 0.479 (the training rate) scores about 0.69 = log(2), the "know nothing" line.

**The two to master before Phase 3:** log loss, and the time-based split. Every result you will quote is a log loss on a time-based split. If you can't explain both in your own words, you can't defend any number in the README.

---

## Part 1: the files, in run order

### `src/config.py`
Every fixed decision in one place: paths, source URLs, edge-case switches, split years, feature lists. **Why:** in an interview, "where is the split defined?" has one answer, and changing a choice means editing one line. **What could go wrong:** someone hard-codes `2023` in another file, the two drift apart, and results silently change. `grep -rn 2023 src/` should only hit `config.py`.

### `src/download.py`
Downloads `ipl_json.zip`, `t20s_male_json.zip` and `t20s_female_json.zip` with Python's built-in `urllib` (no extra library) and unzips them into `data/raw/ipl`, `data/raw/t20i` and `data/raw/t20i_women`. **Why not commit the data?** It is tens of MB zipped and re-downloadable, and Cricsheet updates the files. **What could go wrong:** the next download contains new matches, so counts change. The README records the download date. Cricsheet data is licensed ODC-By (attribution required), so the README must credit Cricsheet.

### `src/parse.py`: the most important file

How Cricsheet stores a match (JSON format v1.3.0): `info` holds teams, dates, `outcome` (`winner`, or `result: "no result"/"tie"`, plus `method: "D/L"` for rain rules). `innings` is a list. The second innings has `target: {runs, overs}`. Each innings has `overs`, a list of `{over: 0-based number, deliveries: [...]}`. Each delivery has `batter`, `bowler`, `runs: {batter, extras, total}`, optional `extras: {wides|noballs|byes|legbyes|penalty: n}`, and optional `wickets: [{player_out, kind}]`. A **delivery** is any ball bowled. A **legal ball** is one that counts toward the 6-ball over, meaning not a wide and not a no-ball. Super overs appear as extra innings with `super_over: true`.

Block by block:
- `is_legal()` returns True unless the delivery has `wides` or `noballs` in its extras. Byes and leg-byes *are* legal balls (the ball was fair, the runs just didn't come off the bat).
- `wickets_on()` lists the dismissals that count. It excludes `retired hurt` and `retired not out`, which Cricsheet stores under `wickets` even though the batter isn't out.
- `skip_reason()` applies the edge-case rules from `config.py` (see `DECISIONS.md`) and returns why a match is dropped, so `skipped.csv` can be audited. It reads the target's overs, not `info.overs`, because 18 files wrongly say `overs: 50`.
- `parse_match()` is the core loop. It keeps three counters (`runs`, `wickets`, `legal`) that hold the state **before** the current delivery. `runs` starts at the chase's `penalty_runs.pre` (penalty runs awarded before the innings, e.g. 10 in India v Pakistan women 2018), usually 0. For each delivery it first **writes a row with the current counters**, then updates them. That order is the leakage guard: a row never contains the result of its own ball. The label `chase_won` comes from `outcome.winner == chasing team`, the final result, and is the same on every row of the match.
- The `delivery_*` / `player_out` / `batter` / `bowler` columns describe what happens **on** that ball. They exist for the plots in Phase 6 and are never features.
- `parse_all()` loops over files, builds the tables, drops 3 files whose scoring contradicts itself (`inconsistent_scoring`: balls recorded after the target was reached, or a winner who never reached it), and derives `balls_remaining = 120 − legal` (clipped at 0) and `runs_needed = target − runs_so_far`.

**Why "state before each delivery"?** It is exactly what the model would see live, and it naturally excludes the state after the last ball, where the outcome is already decided. Including those decided rows would add thousands of trivially easy predictions and make every metric look better.

**What could go wrong:** (1) counting wides as balls, which check 2 catches; (2) reading the label from the wrong team, which check 7 catches; (3) treating the first innings as the chase, which check 8 catches; (4) a DLS game slipping through with a revised target and fewer overs. The `method` and `target.overs` rules drop these, but if Cricsheet ever stores a revision differently, you would get impossible states. **I'm not certain** Cricsheet marks every reduced-overs game consistently, so look at a few rows of `skipped.csv` with reason `reduced_overs`.

### `src/checks.py`: 9 assertions (Prompt 1.4)

| # | Assertion | Bug it catches |
|---|---|---|
| 1 | wickets_lost in 0..9 | counting retired-hurt, or keeping post-innings rows |
| 2 | balls_remaining in 0..120 | wides/no-balls counted as legal balls |
| 3 | one label per match | a bad merge mixing matches |
| 4 | runs_needed ≥ 1 on every row | off-by-one target, rows after the winning hit |
| 5 | runs/wickets/balls never decrease within a match | bad sort order, duplicate match ids |
| 6 | every chase starts at 0 wickets, 0 balls, and 0 runs plus pre-innings penalty runs | dropped first over, state carried across matches |
| 7 | winners reached the target, losers didn't | label read from the wrong team |
| 8 | target = first-innings runs + 1 in ≥ 99% of matches | wrong innings used as the chase |
| 9 | `inconsistent_scoring` drops ≤ 0.1% of matches | the parser silently throwing away real data |

Current result: all 9 pass. Check 8 has 3 exceptions out of 6,576, and check 9 shows 3 drops. **The checks earned their keep:** adding women's data made check 4 fail (two files record balls after the chase was won) and check 7 fail (the parser ignored innings-level penalty runs, a real bug, plus one bad file). **Why assertions rather than eyeballing?** They re-run every time the data changes, and they fail loudly.

### `src/features.py`
`add_features()` computes **required run rate** `rrr = 6 × runs_needed / balls_remaining` (runs per over still needed) and **current run rate** `crr = 6 × runs_so_far / balls_bowled`. **Divide-by-zero:** `balls_remaining` can be 0 in 11 rows (7-ball overs in the data), so we divide by at least 1. `crr` is set to 0 before the first ball. `is_ipl` is 1 for IPL; `is_women` is 1 for women's T20Is; men's T20Is are the baseline (both 0). `assign_split()` maps the year to train/valid/test, and `load_dataset()` asserts that no match is in two splits.

**A subtle number:** the row-level chase win rate in train is 0.479, but the match-level rate is 0.517. Why? A side that loses a chase usually bats all 120 balls, while a side that wins stops early. So lost chases have more rows. This is also why the README reports a **match-weighted** log loss.

### `src/eda.py` (Phase 2)
Win rate vs rrr, wickets and balls remaining, on **train rows only**, so nothing about 2024–26 outcomes influences choices. Bins with fewer than 500 rows are drawn hollow, because rates there are noisy. A second plot shows the average first-innings score by year. It uses no labels and covers all years, which means it does show you the 2025–26 first-innings scores. Say so if asked. **Prompt 2.1:** write your predictions *before* you open `reports/figures/eda_*.png`.

What it shows (don't read this until you've written your predictions):
- Win rate falls steeply as rrr goes from about 6 to 12, and is near zero above 18.
- Win rate vs balls remaining is almost flat until the last ~20 balls and then drops. That is **not** "time running out hurts chasers". It's a **selection effect**: the rows that still exist late in a chase come mostly from close or losing chases, because easy wins have already finished.
- IPL first-innings scores rose from ~160 (2021) to ~196 (2026). Men's T20Is did not (~145–155). Women's T20Is average ~110–127, which is why `is_women` matters: needing 40 off 30 is a different ask there. IPL introduced an "Impact Player" substitution rule around 2023, which is widely credited for higher scores. I'm fairly but not fully sure of the year, so check it before you say it in an interview.
- Base rate log loss: 0.6887 on validation. That's the bar every model must clear.

### `src/metrics.py`
One `score()` function used for every model and split, so comparisons are like for like. It returns log loss, **Brier score** (average of (p − y)², the squared distance between prediction and outcome: 0 is perfect, 0.25 is "always 0.5"), base-rate log loss and Brier using the **train** rate, and match-weighted log loss. Predictions are clipped to [1e-6, 1 − 1e-6] because log(0) is infinite.

### `src/train.py`
- **Logistic:** `make_pipeline(StandardScaler(), LogisticRegression())`. **Standardizing** means subtracting the mean and dividing by the standard deviation, so every feature is on the same scale. That helps the solver and makes coefficients comparable. Because it sits inside a **pipeline**, the scaler's mean and SD are learned from train only when we call `.fit` on train. That's the "scaling fit on train only" check from Prompt 3.2.
- **Gradient boosting** builds hundreds of small **decision trees** (a tree splits rows with if/else rules such as "rrr > 10.5 and wickets ≥ 6"). Each new tree corrects the errors of the ones before it. `HistGradientBoostingClassifier` first buckets each feature into ≤ 255 bins, which makes it fast on 400k rows. It is part of scikit-learn, so no new library.
- The settings (**hyperparameters**, chosen by us rather than learned from data): `max_leaf_nodes` is how many final groups a tree can have (bigger means more complex). `min_samples_leaf` is the smallest group a leaf may describe (bigger means smoother). `l2_regularization` shrinks leaf values toward 0. The number of trees is chosen by **early stopping**: fit up to 400 trees, compute validation log loss after each one with `staged_predict_proba`, keep the best count, then refit with exactly that many.
- **Why not sklearn's built-in early stopping?** It holds out a *random* 10% of training rows, which puts rows of one match on both sides: the same leakage a random split causes. Using the 2024 season keeps the rule "time-based, never random".
- **Monotonic constraints** (`monotonic_cst`) force the model's probability to never rise when runs_needed, wickets_lost or rrr rise, and never fall when balls_remaining or crr rise. They are always on. Without them, the model raised the chase probability after a wicket in 4.9% of validation states (worst +35 points). With crr left free, scoring 8 more runs could *lower* it (22/0 after 2 overs: 25%; 30/0: 18%). The full constraint set costs 0.0006 log loss against no constraints. `DECISIONS.md` has the history, including that crr's sign was chosen after seeing that violation.
- Output: `models/*.pkl` saved with Python's `pickle` (no extra library), `models/chosen.json`, and `reports/validation_results.csv`.

**Results (validation, 2024):**

| Model | Features | Log loss | Brier |
|---|---|---|---|
| base rate (always 0.479) | none | 0.6887 | 0.2478 |
| logistic | base | 0.3500 | |
| logistic | base + target | 0.3411 | |
| logistic | base + is_ipl + is_women | 0.3295 | 0.1059 |
| gradient boosting (best of grid) | base | 0.3241 | |
| gradient boosting (best of grid) | base + target | 0.3293 | |
| gradient boosting, no constraints | base + is_ipl + is_women | 0.3104 | |
| **gradient boosting (chosen)** | base + is_ipl + is_women, monotonic | **0.3110** | **0.1008** |

Brier is in `reports/validation_results.csv` for every row; only the headline rows are copied here.

Within each feature set, the whole 12-point boosting grid landed within 0.0025 log loss of itself. Tuning barely matters here; the features matter. Is halving the base-rate log loss plausible? Yes: a large share of rows are near-decided states (needing 40 off 6, or 5 off 30 with 8 wickets in hand) where any sensible model is confidently right. Look at the calibration counts: ~50% of rows are predicted below 0.1 or above 0.9.

### `src/models.py`
Loads the pickles and `chosen.json` and predicts with each model's own feature list, so no script can feed a model the wrong columns.

### `src/evaluate.py` (Phase 5)
Scores both models on a split, overall and per competition, and draws the **calibration plot**. Predictions are grouped into 10 bins (0–0.1, ..., 0.9–1.0). For each bin it plots the average prediction against the actual win rate. A **calibrated** model sits on the diagonal: of all the times it says 30%, the chaser wins about 30%. Error bars are ±1.96 standard errors, computed as if rows were independent. Rows within a match are correlated, so the true uncertainty is **wider**. A bar chart underneath shows rows per bin, so you can see which points rest on little data.

Validation calibration (gradient boosting): very good below 0.3 and above 0.9. In the 0.3–0.9 range the model is **about 4–5 points too optimistic for the chaser** in every bin (it says 0.35, they win 0.30; says 0.85, they win 0.82). On the men's-only data, in 2024 alone, this gap had a match-level bootstrap 95% interval of 5 to 15 points before `is_ipl` was added, so it isn't noise. It has not been re-measured on the pooled data. On men's data, mid-range IPL chasers did *better* than predicted and T20I chasers *worse*.

Per competition (boosting vs logistic): men's T20I 0.327 vs 0.344, women's T20I 0.268 vs 0.291, IPL 0.383 vs 0.392 (only 70 matches). Say it honestly: the IPL gap is small on few matches, so on IPL alone the extra complexity is not clearly shown to help. **Did women's data help the men's games?** No measurable effect. A men-only model and the pooled model differ by +0.0005 log loss on the 633 men's validation matches (pooled slightly worse), with a match-bootstrap 95% interval of −0.0015 to +0.0024.

**The test guard:** `--split test` writes `reports/TEST_SCORED` and refuses to run again without `--force`. Scoring the test set repeatedly while changing things turns it into a second validation set. Then your "final" number is optimistic, and you can no longer say it was a fair test.

### `src/importance.py` (Prompt 4.4)
**Permutation importance:** shuffle one column in the validation data and measure how much log loss worsens. A big increase means the model relies on it. **Limit 1:** with correlated features, shuffling one leaves the others to cover for it, so each looks less important than the group really is. That's why there is also a **grouped** version (runs_needed + rrr + crr shuffled together: +1.41 log loss for boosting vs +0.90 for rrr alone). **Limit 2:** shuffling creates impossible states, such as 10 balls left with a crr from the first over. **Limit 3:** it measures what *this model* uses, not what causes wins.

Logistic coefficients (per one train standard deviation): `balls_remaining` ≈ 0, which does **not** mean time doesn't matter. Its information is already inside rrr and crr, a textbook case of **multicollinearity** (features that are near-functions of each other, so the split of credit between them is arbitrary). `crr` is positive (+0.29) even though, holding target fixed, scoring faster simply means needing less. The coefficient is "holding rrr and runs_needed fixed", where a higher crr means a higher target was set and the batting is strong. `rrr` has an SD of 18 because of extreme end-of-innings values (e.g. 30 needed off 1 ball gives rrr 180). Capping rrr (for example at 36) is a cheap improvement to try for the logistic model.

### `src/curves.py` (Phase 6)
- `pick_match()` chooses an IPL match (recognisable teams) with a close finish (won with ≤ 3 wickets or ≤ 4 balls to spare, or lost by ≤ 8 runs) and the most **favourite changes**. A change counts only when the probability moves clearly past 50% ± 5 points, so a line wobbling at 49–51% isn't counted as ten swings. The first version counted 15 swings for one match because of exactly that wobble.
- `plot_curve()` draws the probability before every delivery plus the final result (1 or 0), a dashed 50% line, an orange × for each wicket, grey columns for overs of 15+ runs (labelled with the runs), and black ticks for favourite changes.
- `counterfactuals()` handles Prompt 6.5. For each wicket, it compares the model's prediction right after the ball with the same state minus that wicket. "All else equal" means the ball still happened, so this is effectively "a dot ball instead of a wicket". For each big over, it compares the end-of-over state with the same state where the over gave a **par** of 7.6 runs (the average train over). Bars are actual minus counterfactual, in percentage points. Events that end the match are skipped, because the model never saw finished states.
- **Why this is a claim about the model, not cricket:** it changes one number and asks the model again. In reality a wicket also changes who bats next and how the bowling side sets its field. None of that is in our features.

Validation example: **RCB chasing 223 vs KKR, 21 Apr 2024, lost by 1 run**. The model starts RCB at 8%, peaks at 68% after overs 10 and 11 went for 22 and 15 runs, falls with four wickets in overs 11–13, and spikes to 74% when RCB need 3 off 2 balls with 2 wickets left, before the last two wickets. Wickets cost RCB 9 to 10 points each early, 11 to 18 points in overs 11–13, and 3 to 10 points in the last three overs. The 22-run 10th over was worth +25 points against a par over. Before crr was constrained, one 15-run over showed as *costing* RCB 6 points; it now shows +4.

### `src/bootstrap.py` (Prompt 6.6)
Resample the 3,675 **training matches** with replacement (a match drawn twice brings all its rows twice), refit boosting with the chosen settings, predict the chosen match, and repeat 200 times. The band is the 5th–95th percentile at each ball. **Why matches, not rows:** rows of one match are near-copies. Resampling rows pretends there are 400k independent pieces of evidence when there are ~3,700 matches, so the band would come out far too narrow. **How many resamples:** compare the band from the first half with the band from all of them. At 200, the edges move 0.6 points on average, which is stable enough.

**What it found, and how it changed.** With the final model the band is 16 points wide (median over balls), 25 at the 90th percentile, 44 at its widest. It used to be much worse: 43 points (median) in overs 10–16 on the men's-only model, and 30 overall on the pooled model before crr was constrained. I checked it wasn't a bug, and the cause was `crr`. RCB were scoring at 12 an over chasing 223, and only 453 training rows have crr ≥ 11.5 with 40–56 balls left. Each resample saw a different handful of such chases, and an unconstrained crr let the prediction swing either way. Constraining crr to only push the probability up removed most of that freedom. The same change fixed the "more runs hurts" violation and slightly improved log loss. Measured on the men's-only model (not re-run since): logistic regression on the same resamples gave a ~6-point band; changing only the random seed moved this prediction by about ±3 points, because the binning step samples 200k rows; and leaf size (50 vs 500 vs 2,000) did not shrink the band. **The honest summary:** the band is still widest in modern 220+ chases, where the model has seen the fewest similar games and where scoring is drifting.

---

## Part 2: leakage audit (Prompt 5.3), stage by stage

| Stage | What to check | What leakage would look like | Status |
|---|---|---|---|
| Parsing | Rows written before counters update | A row containing its own ball's runs | `parse_match` writes, then updates; check 6 |
| Labels | Read from `outcome.winner` only | Label derived from final score of the row's future | Same label all rows; check 3, 7 |
| Features | No `delivery_*`, batter, bowler, final score | Suspiciously low log loss (< 0.2) | Feature lists in `config.py` only |
| Split | By year; one match in one split | Random split; rows of one match on both sides | Asserted in `load_dataset` |
| Scaling | Fit on train only | Scaler fit on all rows | Inside the pipeline, `.fit(train)` |
| Tuning | Validation only; early stopping by year | sklearn's random-holdout early stopping | `staged_predict_proba` on 2024 |
| Feature choice | Chosen on validation | `is_ipl` chosen after viewing validation calibration; crr's monotonic sign chosen after seeing a validation violation | **Mild validation overuse, disclosed** |
| Evaluation | Base rate from train; test once | Base rate from scored rows; repeated test runs | `metrics.score`, `TEST_SCORED` guard |
| EDA | Train rows only for outcome plots | Plotting test win rates, then choosing features | Drift plot shows test first-innings scores (no labels) |

---

## Part 3: what is left for you, and why I didn't do it

These prompts need *your* words or *your* predictions. If I wrote them, you couldn't defend them, and some (2.1, 5.4) only work if you commit before seeing results.

1. **0.1:** write your 2–3 sentence problem statement.
2. **1.2:** read `DECISIONS.md` and confirm or change each choice.
3. **2.1:** write predictions for the four EDA plots **before opening them**.
4. **2.4, 3.3, 4.3:** your hypotheses and explanations. The numbers are in `reports/`.
5. **5.4:** write expected test log loss for each model and a "this would mean a bug" threshold. Then run `python -m src.evaluate --split test` **once**. A sensible bug threshold: boosting test log loss below ~0.25, or above the base rate's ~0.69.
6. **6.1–6.4:** after the test run, `python -m src.curves` picks a test-season match. Then `python -m src.bootstrap --match-id <that id> --n 200`.
7. **7.1–7.4:** README text, limitations, resume bullets. Every number must come from `reports/metrics_test.csv`.
8. **Phase 8 (live demo)** is built and tested offline; see `docs/phase8_live.md` and `docs/first_live_run.md`. It is optional and the real-provider field names are still unverified.

---

## Part 4: interview two-liners

- **Why split by season?** "The model is used on future matches and scoring drifts, IPL first-innings averages rose ~35 runs in five years. A random split would put balls from the same match in train and test and hide that drift."
- **Why log loss and not accuracy?** "The product is the probability itself. Accuracy only checks which side of 50% you're on, so it rewards a model that says 51% and 99% equally."
- **Why did boosting win?** "Wickets matter more late and run rate interacts with wickets in hand. Logistic regression can't bend to that without hand-made features, and boosting can. On IPL alone the gain was small, 0.383 vs 0.392 on 70 matches, so I don't oversell it."
- **What is the biggest weakness?** "Mid-range predictions in 2024 were 4–5 points too optimistic for chasers, and the bootstrap band is widest in high-scoring modern chases. The model has seen few 220+ chases, and those are becoming normal."

---

## Part 5: resources to check what I've told you

- Cricsheet JSON format, the source of truth for every field: https://cricsheet.org/format/json/
- scikit-learn user guide: *Probability calibration*, *Histogram-Based Gradient Boosting* (includes monotonic constraints), and *Permutation feature importance* (with its warning about correlated features). All are on scikit-learn.org under the User Guide.
- James, Witten, Hastie & Tibshirani, *An Introduction to Statistical Learning* (free PDF at statlearning.com): Chapter 4 (logistic regression) and Chapter 8 (trees and boosting). It's the right level for an applied math sophomore.
- StatQuest with Josh Starmer (YouTube): the *Logistic Regression* and *Gradient Boost* series. They're short and visual, good before Phase 3 and Phase 4.
- Brier, G. W. (1950), "Verification of forecasts expressed in terms of probability", *Monthly Weather Review*: where the Brier score comes from.
- Niculescu-Mizil & Caruana (2005), "Predicting good probabilities with supervised learning", ICML: why boosted trees are often miscalibrated, and how calibration plots reveal it.
- Duckworth & Lewis (1998), "A fair method for resetting the target in interrupted one-day cricket matches", *Journal of the Operational Research Society*: the original resources idea (wickets × balls). It's the classic prior work to cite, and the reason we dropped DLS games.
