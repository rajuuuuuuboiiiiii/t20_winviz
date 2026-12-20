# Phase 8: live demo

**Status (19 Dec 2026):** the live client, both provider adapters, the replay and mock sources, the live plot and the self-test are built and were run. Both real APIs were called and their error responses handled correctly. **No real match has been predicted live yet**, because that needs your API key. CricketData and Sportmonks take the key as a URL parameter, and this environment's credential mechanism can only add headers, so the first real run has to happen on your machine (see the end).

## 8.1 Choosing a source: what the providers' own pages say

Read from cricketdata.org and docs.sportmonks.com / sportmonks.com on 19 Dec 2026. Prices change, so re-check before paying.

| | CricketData.org | Sportmonks Cricket API v2 |
|---|---|---|
| Live endpoint | `https://api.cricapi.com/v1/currentMatches?apikey=KEY&offset=0` (all current matches in one call) | `https://cricket.sportmonks.com/api/v2.0/fixtures/{id}?api_token=KEY&include=runs` (also `livescores`) |
| Ball-by-ball | Paid plans ("Ball by Ball" listed under paid). The pricing page also says "FREE vs PAID changes usage volume, not data type", which contradicts that. **Unclear** | Included on every paid plan ("Ball by ball is not a premium upgrade") |
| Free tier | "Lifetime Free", 100 hits per day | Pricing page: paid plans only, with a 14-day free trial. Docs page (last updated ~1 year ago): a free plan covering T20Is, BBL and CSA T20 Challenge. **Conflict: trust the pricing page and confirm at signup** |
| Paid plans | $5.99 / $12.99 / $29.99 / $64.99 a month for 2,000 / 10,000 / 100,000 / unlimited hits a day | €29 (20+ leagues incl. IPL, BBL, PSL, Blast, ICC T20 World Cups), €75 (60+ leagues, adds T20Is/ODIs), €129 (all 100+), ex VAT |
| Rate limit | Hits per day (above) | 2,000 calls per hour per endpoint; HTTP 429 when exceeded, reset an hour after the first call |
| Latency | "data is always a few minutes behind real-time" (pricing page) vs "within 1 minute of the event" (live-score guide), entered manually by their team | "Live scores, minute to minute" (marketing). No number given: measure it |
| Errors | HTTP 200 with `{"status":"failure","reason":"Invalid API Key"}` (confirmed live) | HTTP 401 `Unauthenticated`, 403 plan, 404, 429 (docs, and 401 confirmed live) |
| Terms | Not read in detail: read https://cricketdata.org/terms-of-use/ before publishing anything | Not read in detail: read the Terms of Service linked from the pricing page |

**What the budget means:** one T20 chase is about 90 minutes. Polling every 30 s is about 180 calls. CricketData's free 100 a day doesn't cover one full chase at 30 s, but it does at 60 s (~90 calls) if that's your only use that day. Sportmonks' 2,000 an hour is plenty, but costs at least €29 a month after the trial, and IPL needs at least that plan.

**My recommendation:** to build and rehearse a demo, start with CricketData's free key and poll every 60 s. This model only needs runs, wickets, overs and the target, which `currentMatches` gives. Move to Sportmonks only if you need a firm latency or IPL coverage you can rely on.

### Field names: verified vs assumed

| Adapter | Verified from docs or live pages | Assumed (checked automatically on the first real response) |
|---|---|---|
| `CricketDataSource` | `status`, `data`, `id`, `score` list; per-team "Inning 1" labels; revision text "N Overs game ... target T" | score keys `r`, `w`, `o`, `inning` (shown only in an image we couldn't load) |
| `SportmonksSource` | `status` ("1st Innings", "Finished"), `note`, `super_over`, `winner_team_id`, `rpc_target`, `rpc_overs`, `include=runs` | runs keys `team_id`, `inning`, `score`, `wickets`, `overs`; and that `rpc_target`/`rpc_overs` mean the revised target and overs (not defined in the docs) |

If an assumed key is wrong, the client stops on the first poll with "expected keys [...] not found; the response has [...]". Edit the constant at the top of that class in `src/live_sources.py`.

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
| `competition` | `ipl`, `t20i` (men's) or `t20i_women` | Not read from the feed; you pass `--competition`, which sets the model's `is_ipl` / `is_women` flags | Don't run the model on other leagues (Big Bash, WPL, The Hundred) or ODIs: it never saw them. A wrong flag silently shifts every prediction |

## 8.3 The code

| File | What it does |
|---|---|
| `src/live_sources.py` | `CricketDataSource` and `SportmonksSource` (real providers), `ReplaySource` (a Cricsheet file as a fake feed, with injectable faults), `MappedJsonSource` (any HTTP JSON API plus a mapping file), `overs_to_legal_balls`, `get_path`, and `SourceError` (`retry_after`, `fatal`) |
| `src/live_client.py` | Poll loop: fetch, check the transition, decide whether the model may be used, predict with the saved gradient-boosting model, append to `reports/live/<id>.csv`. It survives network errors, 429s and missing fields, and stops on a bad key, a decided chase, a super over, or `--max-polls` |
| `src/live_plot.py` | Redraws the curve from the CSV, once or every N seconds (`--watch`). Warnings show as orange ticks. The line breaks where the model was not used |
| `src/mock_api.py` | Local HTTP server in a **made-up** response shape that misbehaves on purpose: 429 on every 7th call, a missing field on call 20, 401 on a wrong key |
| `src/live_selftest.py` | Unit checks; provider adapters on synthetic responses (target derivation, rain revision, super over, wrong key names); then proves the live path gives the same probability as the batch pipeline for every state of a replayed match |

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

Against the real servers, with a deliberately invalid key (no key of yours was used):

```bash
CRICKETDATA_API_KEY=invalid-test-key python -m src.live_client --provider cricketdata --match-id x --competition ipl --max-polls 1
```

prints `CricketData: Invalid API Key`, then `stopping: cannot recover`. The same with `--provider sportmonks` prints `HTTP 401: check the API key and your plan`.

**Your first real match:** the full checklist, with match, times and call budget, is in `docs/first_live_run.md`. Short version, on your own machine: sign up for a CricketData free key, then:

```bash
export CRICKETDATA_API_KEY=your-key-here
```

Find the match id in the `currentMatches` response, then:

```bash
python -m src.live_client --provider cricketdata --match-id <id> --competition ipl --interval 60 --max-polls 95
```

```bash
python -m src.live_plot reports/live/<id>.csv --watch 30
```

Afterwards, compare the final row with the official scorecard (that's the self-consistency check the client can't do), and note how far `polled_at` lagged the TV. The replays use a 2024 validation match and a 2020 tied match, not your 2025–26 test seasons, so the one-shot test is still untouched.
