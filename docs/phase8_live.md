# Phase 8: live demo

**Status (19 Dec 2026):** the live client, the replay and mock sources, the live plot and the self-test are built and were run. **No real provider has been connected.** The build session could not reach CricketData.org or Sportmonks (both blocked by the session's network allowlist; their docs sites didn't resolve either), and there's no API key. Everything below that concerns a real provider is a checklist for you to fill from their docs, not a fact I verified.

## 8.1 Choosing a source: what I could not verify

You asked me not to assume prices or limits from memory, and I couldn't read either site. So this table lists **what to look up**, not answers.

| Question | CricketData.org (api.cricapi.com) | Sportmonks Cricket API | Why it matters |
|---|---|---|---|
| Ball-by-ball on the free tier? | check pricing page | check plans page | Without it you only get the score, which is enough for this model, since the model uses aggregate state only |
| Request limit (per day / per hour) | check | check | A 20-over chase is ~90 minutes. Polling every 30 s is ~180 calls per match |
| How late data arrives | check docs or measure | check docs or measure | Measure it yourself: compare `provider_time` with the TV clock and use `--max-lag` |
| Which competitions are covered (IPL? T20Is?) | check | check (free plans are often league-limited, so verify) | The model knows only IPL and men's T20Is |
| Attribution / display / caching terms | check terms page | check terms page | A public demo shows their data, so the terms decide what you may publish |
| How the key is passed (query param or header) | check | check | Goes in the mapping file's `url`; the key itself stays in an environment variable |

My view, which you should check against the docs: this model only needs **runs, wickets, legal balls and the target**, so a plain live-score endpoint is enough and ball-by-ball is a nice-to-have. Pick whichever provider gives that for your competitions with enough calls per match on a plan you can afford, and whose terms let you show the curve publicly.

## 8.2 Mapping the fields: where a provider can differ from Phase 1

Write one mapping file per provider by copying `config/live_mapping_mock.json` and filling in the dotted paths from a real sample response (`data.score.1.r` means `body["data"]["score"][1]["r"]`). Then check each line below against the docs:

| Model input | Phase 1 definition | How a provider can differ | What to do |
|---|---|---|---|
| `legal_balls` | Legal balls only. Wides and no-balls don't count | Overs shown as `12.3` might count *all* deliveries, or be a decimal (12.5 = 12½ overs) | `overs_to_legal_balls` rejects `x.6`–`x.9`. Compare one live over ball by ball with the TV to confirm extras aren't counted |
| `wickets` | Retired hurt / retired not out are not wickets | A provider may count a retirement as a wicket | Check a match with a retirement; otherwise state it as a limitation |
| `runs` | Includes all extras, including penalty runs | Some feeds show batting runs only, or add penalty runs late | Compare the feed's total with the official scorecard after the match |
| `target_runs` | First-innings runs + 1, **including revisions** | May show the first-innings score (off by one), or not update after DLS | If the target equals the first-innings total, add 1 in your mapping step and note it |
| `target_overs` | 20 unless revised | May be missing entirely | If missing, the client can't detect a revision. Treat it as unknown, and don't use the model in rain-affected games |
| `innings` | 2 = chase, 3+ = super over | Super over may be numbered 3, or flagged separately | Check a tied match's response. The client stops at innings ≥ 3 |
| `competition` | IPL or men's T20I | Not a model input from the feed; you pass `--competition` | Don't run the model on women's games, other leagues or ODIs: it never saw them |

## 8.3 The code

| File | What it does |
|---|---|
| `src/live_sources.py` | `ReplaySource` (a Cricsheet file as a fake feed, with injectable faults), `MappedJsonSource` (any HTTP JSON API plus a mapping file), `overs_to_legal_balls`, `get_path`, and `SourceError` (`retry_after`, `fatal`) |
| `src/live_client.py` | Poll loop: fetch, check the transition, decide whether the model may be used, predict with the saved gradient-boosting model, append to `reports/live/<id>.csv`. It survives network errors, 429s and missing fields, and stops on a bad key, a decided chase, a super over, or `--max-polls` |
| `src/live_plot.py` | Redraws the curve from the CSV, once or every N seconds (`--watch`). Warnings show as orange ticks. The line breaks where the model was not used |
| `src/mock_api.py` | Local HTTP server in a **made-up** response shape that misbehaves on purpose: 429 on every 7th call, a missing field on call 20, 401 on a wrong key |
| `src/live_selftest.py` | Unit checks, then proves the live path gives the same probability as the batch pipeline for every state of a replayed match |

**The API key:** the mapping names an environment variable (`api_key_env`), never the key. `.env` is in `.gitignore`. Set the key with `export NAME=...` in your shell.

Why `urllib` and not `requests`: it's in the standard library, so the stack stays as agreed, and one GET per poll doesn't need more.

## 8.4 Five ways the live feed can make the model wrong, and how each is detected

Each was rehearsed with `--faults` on the replay, or with a real tied match:

| Failure | How it's detected | What the client does | Seen in the run |
|---|---|---|---|
| **Late or stale data** | `provider_time` earlier than the previous state's; with `--max-lag S`, older than S seconds by the wall clock | Writes the row with a warning | `stale data: provider time went back 240s` at 6.4 ov |
| **Revised target** (rain / DLS) | Target runs or overs change mid-chase, or `target_overs != 20` | Withholds the prediction (`revised_target`), uses the revised ball limit to decide when the chase ends | `target changed 223/20 ov -> 211/18 ov`, then predictions withheld, chase ended at 18.0 ov |
| **Super over** | `innings >= 3`; scores level at the end are reported as a `tie`, not a loss | Stops: the model never saw super overs | Real match MI vs KXIP, 18 Oct 2020: `tie`, then `super_over`, stop |
| **Wrong ball count** | Legal balls jump by more than 1 between polls, or go backwards | Warns. The prediction is still valid because the state is cumulative; only the curve loses detail | `3 legal ball(s) not seen between polls` at 5.3 ov |
| **Missing or late wicket** | Wickets change with no new legal ball, or go down (a correction) | Warns; the next poll's state is used | `wicket with no new legal ball` at 11.1 ov |

What these checks **can't** catch: a feed that is wrong but self-consistent (for example, it silently counts wides as balls on every poll). Only comparing against an official scorecard after the match catches that. Do it for the first real match you run.

## Commands that were run (all passed)

```bash
python -m src.live_selftest data/raw/ipl/1426274.json
```

```bash
python -m src.live_client --replay data/raw/ipl/1426274.json --competition ipl --faults gap,stale,wicket_lag,revised --out reports/live/1426274_replay_faults.csv --quiet
```

```bash
python -m src.live_client --replay data/raw/ipl/1216517.json --competition ipl --out reports/live/1216517_super_over.csv --quiet
```

The HTTP path, in two terminals:

```bash
export MOCK_API_KEY=demo && python -m src.mock_api data/raw/ipl/1426274.json --port 8765
```

```bash
export MOCK_API_KEY=demo && python -m src.live_client --mapping config/live_mapping_mock.json --match-id 1426274 --competition ipl --interval 0.05 --out reports/live/1426274_http.csv --quiet
```

And to watch the curve while it runs:

```bash
python -m src.live_plot reports/live/1426274_http.csv --watch 2
```

Results: self-test 123/123 states equal to the batch model (max difference 5e-05, from rounding). All four injected faults plus the real super over were detected. Over HTTP: 20 rate-limit responses waited out, the missing field reported and survived, wrong and missing keys stopped with a clear message, and 123 rows written.

**For a real match:** copy the mapping file, fill the paths from the provider's docs, set the key in an environment variable, and run the client with `--interval 30` and a `--max-polls` that fits your daily quota. The replays use a 2024 validation match and a 2020 tied match, not your 2025–26 test seasons, so the one-shot test is still untouched.
