# First live run: checklist

**Target match:** India vs Sri Lanka, men's T20, Niranjan Shah Stadium, Rajkot, **Tue 22 Dec 2026**.
**Start time:** about **13:30 GMT = 5:30 am Pacific** (7:00 pm India). This is inferred from CricketData's public schedule countdown on 20 Dec (the countdown for another match lined up exactly with its listed start), not from an official fixture. **Confirm it on the BCCI or ICC site.**
**Chase window:** roughly **7:10–8:50 am Pacific** (first innings ~85 min plus a ~15 min break).

Why this match: it's a men's T20 international between full members, the kind of game the model was trained on, so pass `--competition t20i`. Other T20s this week are the Big Bash, ILT20 and softball games, which the model never saw, so its numbers there would mean nothing. A women's T20 international would also work (`--competition t20i_women`), but a women's league game would not. A backup is the Thailand men's T20I tri-series (21 Dec, teams still TBC).

## Hit budget (free CricketData plan: 100 calls a day)

| When | Command | Calls |
|---|---|---|
| Mon 21 Dec, any time | `--list` (key check + ids) | 1 (+1 if no match had a score yet) |
| Tue 22 Dec, ~6:45 am PT | `--list` to get the match id | 1 |
| Tue 22 Dec, innings break | client, `--interval 75 --max-polls 90` | ≤ 90 |
| Spare for restarts | | ~8 |

Why 75 s and not 60 s: 90 polls at 75 s covers 112 minutes of chase. At 60 s you would need ~95 polls for a 95-minute chase, so a slow innings (drinks, reviews) would run out of calls in the last overs, which is exactly when the curve moves most. **Unknown:** when CricketData's "day" resets (UTC midnight or 24 h rolling). Their responses report hit usage, so look at it in the `--list` output on Monday.

## Before match day (Mon 21 Dec)

1. Get the code and install it:

```bash
git pull
```

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

2. **Train the models.** `models/` is not in git, so the client has nothing to load until you do. This takes about 10 minutes:

```bash
./run_all.sh
```

3. Sign up at cricketdata.org for the free key. Put it in your shell, never in a file in the repo:

```bash
export CRICKETDATA_API_KEY=your-key-here
```

4. Run the key check (1 call):

```bash
python -m src.live_client --provider cricketdata --list
```

   - `score keys [...] OK on N score entries`: the adapter's guessed key names are right. You're ready.
   - `expected keys [...] not found; the response has [...]`: edit `SCORE_KEYS` at the top of `CricketDataSource` in `src/live_sources.py` to the names it printed, then run the self-test (`python -m src.live_selftest`).
   - `no match has a score yet`: try again when some match is live.

## Match day (Tue 22 Dec, Pacific times)

| Time | Do |
|---|---|
| ~6:45 | `--list` again and copy the India vs Sri Lanka id. **Unknown:** whether `currentMatches` lists a match before it starts. If it isn't there yet, list again once it's live. |
| End of first innings (~7:00–7:15) | Start the client. **Not earlier:** every poll during the first innings spends a call and predicts nothing. |
| During | Second terminal: the live plot, redrawn every 60 s. |
| After the result | The client stops by itself and the plot freezes. |

Terminal 1:

```bash
python -m src.live_client --provider cricketdata --match-id <id> --competition t20i --interval 75 --max-polls 90
```

Terminal 2:

```bash
python -m src.live_plot reports/live/<id>.csv --watch 60
```

**If something goes wrong during the match:**
- `expected keys ... not found`: fix `SCORE_KEYS` as above and restart. The CSV keeps appending.
- `match ... is not in currentMatches right now`: wrong id. Press Ctrl+C, because it retries every 2 minutes and spends calls.
- Rain: `revised_target`, predictions withheld. That's correct, because the model only knows full 20-over chases.
- `Invalid API Key`: the key isn't set in *this* terminal. Export it again.

## After the match

1. **Check against the official scorecard:** the last CSV row's runs, wickets and overs should match it. The client can't detect a feed that is wrong but consistent; this check can.
2. **Lag:** for two or three wickets, note the TV time and the `polled_at` of the row where the wicket appears. That's your measured latency, versus CricketData's "within 1 minute" / "a few minutes behind".
3. **Later, when Cricsheet publishes this match** (usually days to weeks), replay it and compare it with your live curve. Any difference is caused by the feed (late or skipped balls), because the model is the same:

```bash
python -m src.live_client --replay data/raw/t20i/<cricsheet id>.json --competition t20i --out reports/live/<id>_cricsheet.csv
```

## Reading the curve honestly

- On the 2024 validation season, the model was **4–8 points too optimistic for the chaser** between 30% and 90%. A live 60% is closer to 53–56%.
- For targets above ~200 it rests on few training chases, so treat the middle overs as rough (see the bootstrap band in `docs/walkthrough.md`).
- It knows nothing about players, pitch, dew or who is batting next. A ball-by-ball 80% isn't an expert's 80%.
- This match isn't in the Cricsheet download, so watching it doesn't touch your untouched 2025–26 test set.
