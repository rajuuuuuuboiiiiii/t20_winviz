"""Phase 8: where live match state comes from.

Every source returns the same small dictionary (a "LiveState"), so the client,
the model and the CSV never care which provider is behind it:

    match_id       str        provider's id for the match
    innings        int        1 = first innings, 2 = the chase, 3+ = super over
    batting_team   str
    target_runs    int|None   runs the chasing side must reach
    target_overs   int|None   overs available for the chase (20 unless revised)
    runs           int        chasing side's runs so far
    wickets        int        wickets lost so far
    legal_balls    int        legal balls bowled so far (wides/no-balls excluded)
    provider_time  str|None   when the provider says this state was true (ISO 8601)
    complete       bool       provider says the match is over
    note           str        free text, e.g. the last event

Sources:
    ReplaySource      a Cricsheet JSON file played back ball by ball. Works offline.
                      Used to run and test the client, and to rehearse failures.
    MappedJsonSource  any HTTP JSON API. A mapping file says where each field
                      lives in the provider's response (see config/).
"""
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

NOT_A_WICKET = ("retired hurt", "retired not out")   # same rule as Phase 1


class SourceError(Exception):
    """A fetch failed in a way the client should report and survive.

    retry_after: seconds to wait before trying again (rate limits), or None.
    fatal: True if retrying cannot help (bad API key, bad mapping file).
    """

    def __init__(self, message, retry_after=None, fatal=False):
        super().__init__(message)
        self.retry_after = retry_after
        self.fatal = fatal


# ======================================================================= helpers
def overs_to_legal_balls(overs) -> int:
    """'12.3' or 12.3 -> 75 legal balls. The digit after the dot is legal balls in
    the current over (0-5), NOT a decimal fraction: 12.3 overs = 12*6 + 3.
    Raises ValueError for impossible values such as '12.7'."""
    text = str(overs).strip()
    m = re.fullmatch(r"(\d+)(?:\.(\d))?", text)
    if not m:
        raise ValueError(f"cannot read overs value {overs!r}")
    full, balls = int(m.group(1)), int(m.group(2) or 0)
    if balls > 5:
        raise ValueError(f"overs value {overs!r} has {balls} balls in an over")
    return 6 * full + balls


def get_path(obj, path: str):
    """Follow a dotted path such as 'data.score.1.r' through dicts and lists.
    Returns None if any step is missing, instead of crashing."""
    for part in path.split("."):
        if isinstance(obj, list):
            if not part.lstrip("-").isdigit() or int(part) >= len(obj) or -int(part) > len(obj):
                return None
            obj = obj[int(part)]
        elif isinstance(obj, dict):
            if part not in obj:
                return None
            obj = obj[part]
        else:
            return None
    return obj


def http_get_json(url: str, timeout: float = 15.0) -> dict:
    """GET a URL and parse JSON, turning every failure into a SourceError."""
    req = urllib.request.Request(url, headers={"User-Agent": "t20-winviz/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 429:  # Too Many Requests: wait as long as the server asks
            retry = e.headers.get("Retry-After", "")
            raise SourceError("rate limited (HTTP 429)",
                              retry_after=float(retry) if retry.isdigit() else 60.0)
        if e.code in (401, 403):
            raise SourceError(f"HTTP {e.code}: check the API key and your plan", fatal=True)
        if e.code == 404:
            raise SourceError("HTTP 404: unknown match id or endpoint", fatal=True)
        raise SourceError(f"HTTP {e.code} from provider", retry_after=30.0)
    except urllib.error.URLError as e:
        raise SourceError(f"network error: {e.reason}", retry_after=30.0)
    except (TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as e:
        raise SourceError(f"bad or slow response: {e}", retry_after=30.0)


# ======================================================================= replay
class ReplaySource:
    """Play a Cricsheet match back as if it were a live feed, one poll per delivery.

    faults (Prompt 8.4 rehearsal), each fires once at a fixed point of the chase:
        "gap"          3 deliveries are never reported         -> wrong ball count
        "stale"        an old state is re-sent, 4 minutes old  -> late data
        "wicket_lag"   a wicket is reported one poll late      -> missing wicket
        "revised"      at 80% of the chase the target is cut by 12 runs and the
                       chase to 18 overs (a made-up rain revision) -> revised target
    Super overs are not faked: replay a real tied match (e.g. data/raw/ipl/1216517.json)
    and the feed reports innings 3 after the chase, as a live API would.
    """

    FAULTS = ("gap", "stale", "wicket_lag", "revised")
    REVISED_OVERS = 18

    def __init__(self, path, faults=()):
        path = Path(path)
        self.match = json.loads(path.read_text())
        self.match_id = path.stem
        self.faults = set(faults)
        unknown = self.faults - set(self.FAULTS)
        if unknown:
            raise ValueError(f"unknown faults {sorted(unknown)}; choose from {self.FAULTS}")
        innings = [i for i in self.match["innings"] if not i.get("super_over")]
        if len(innings) < 2 or "target" not in innings[1]:
            raise ValueError(f"{path.name} has no second innings to replay")
        self.chase = innings[1]
        self.super_overs = [i for i in self.match["innings"] if i.get("super_over")]
        self.deliveries = [d for o in self.chase["overs"] for d in o["deliveries"]]
        n = len(self.deliveries)
        self.fire_at = {"gap": n // 4, "stale": n // 3, "revised": int(n * 0.8)}
        self.fired = set()
        self.pos = 0                    # deliveries that have "happened"
        self.clock = datetime(2026, 1, 1, 14, 0, tzinfo=timezone.utc)  # fake match clock
        self.last = None
        self.pending_wicket_fix = False

    def _true_state(self, k):
        """Exact state after k deliveries, using the Phase 1 rules."""
        runs = wickets = legal = 0
        for d in self.deliveries[:k]:
            runs += d["runs"]["total"]
            wickets += sum(1 for w in d.get("wickets", []) if w["kind"] not in NOT_A_WICKET)
            ex = d.get("extras", {})
            legal += int("wides" not in ex and "noballs" not in ex)
        d = self.deliveries[k - 1] if k else None
        note = "start of chase" if d is None else (
            f"{d['bowler']} to {d['batter']}, {d['runs']['total']}"
            + (" WICKET " + d["wickets"][0]["player_out"] if d.get("wickets") else ""))
        return {"match_id": self.match_id, "innings": 2, "batting_team": self.chase["team"],
                "target_runs": int(self.chase["target"]["runs"]),
                "target_overs": int(self.chase["target"].get("overs", 20)),
                "runs": runs, "wickets": wickets, "legal_balls": legal,
                "provider_time": self.clock.isoformat(),
                # A tied match is not complete at the end of the chase if a super over follows.
                "complete": k >= len(self.deliveries) and not self.super_overs,
                "note": note}

    def _fault(self, name, condition=True):
        """True exactly once: the first time `name` is enabled and condition holds."""
        if name in self.faults and name not in self.fired and condition:
            self.fired.add(name)
            return True
        return False

    def fetch(self) -> dict:
        # A wicket held back last poll is now reported, with no new ball (a correction).
        if self.pending_wicket_fix:
            self.pending_wicket_fix = False
            self.last = self._finish(self._true_state(self.pos))
            return self.last

        if self.pos >= len(self.deliveries):            # chase over
            if self.super_overs and "super_over_sent" not in self.fired:
                self.fired.add("super_over_sent")
                so = self.super_overs[0]
                return dict(self.last, innings=3, batting_team=so["team"], complete=False,
                            note=f"super over: {so['team']} batting")
            return dict(self.last, complete=True)

        if self._fault("stale", self.pos >= self.fire_at["stale"]):
            return dict(self.last, provider_time=(self.clock - timedelta(minutes=4)).isoformat(),
                        note="(re-sent old state)")

        self.pos += 1
        if self._fault("gap", self.pos >= self.fire_at["gap"]):
            self.pos = min(self.pos + 3, len(self.deliveries))
        self.clock += timedelta(seconds=40)
        state = self._true_state(self.pos)

        if self.last and state["wickets"] > self.last["wickets"] and self.last["wickets"] >= 2 \
                and self._fault("wicket_lag"):
            state = dict(state, wickets=state["wickets"] - 1, note=state["note"] + " (not yet in feed)")
            self.pending_wicket_fix = True

        self.last = self._finish(state)
        return self.last

    def _finish(self, state):
        if "revised" in self.faults and self.pos >= self.fire_at["revised"]:
            self.fired.add("revised")
            state = dict(state, target_overs=self.REVISED_OVERS,
                         target_runs=state["target_runs"] - 12)
            if state["legal_balls"] >= 6 * self.REVISED_OVERS:   # the shortened chase is over
                self.pos = len(self.deliveries)
                self.super_overs = []          # the made-up revision ends the match here
                state["complete"] = True
        return state


# ======================================================================= any JSON API
class MappedJsonSource:
    """Poll an HTTP JSON API and pull LiveState fields out with a mapping file.

    The mapping file (JSON) looks like config/live_mapping_mock.json:
        "url": request URL; "{match_id}" and "{api_key}" are filled in
        "api_key_env": name of the environment variable holding the key (or null)
        "fields": LiveState field -> dotted path in the response
        "overs_field": path to an overs value like "12.3" (used if legal_balls is absent)
        "error_path"/"error_values": where the provider says a call failed, e.g. quota
    You write one mapping per provider from that provider's docs. The key itself is
    never written in the file: only the variable name.
    """

    REQUIRED = ("innings", "target_runs", "runs", "wickets")

    def __init__(self, mapping_path, match_id):
        self.mapping = json.loads(Path(mapping_path).read_text())
        self.match_id = str(match_id)
        env = self.mapping.get("api_key_env")
        self.api_key = ""
        if env:
            self.api_key = os.environ.get(env, "").strip()
            if not self.api_key:
                raise SourceError(f"set the {env} environment variable to your API key "
                                  f"(export {env}=...); keep it out of git", fatal=True)

    def url(self):
        return self.mapping["url"].format(match_id=urllib.parse.quote(self.match_id),
                                          api_key=urllib.parse.quote(self.api_key))

    def fetch(self) -> dict:
        body = http_get_json(self.url())
        m = self.mapping
        # Some APIs answer HTTP 200 but put "failure" / "quota exceeded" in the body.
        if m.get("error_path"):
            err = get_path(body, m["error_path"])
            if err is not None and str(err) in m.get("error_values", []):
                raise SourceError(f"provider reported {err!r}", retry_after=m.get("error_retry_s", 300))

        state = {name: get_path(body, path) for name, path in m["fields"].items()}
        state["match_id"] = self.match_id
        if state.get("legal_balls") is None and m.get("overs_field"):
            overs = get_path(body, m["overs_field"])
            if overs is not None:
                try:
                    state["legal_balls"] = overs_to_legal_balls(overs)
                except ValueError as e:
                    raise SourceError(f"bad overs value: {e}", retry_after=m.get("poll_s", 30))
        missing = [f for f in self.REQUIRED + ("legal_balls",) if state.get(f) is None]
        if missing:
            raise SourceError(f"response is missing {missing}; check the mapping or wait",
                              retry_after=m.get("poll_s", 30))
        for f in ("innings", "target_runs", "runs", "wickets", "legal_balls"):
            try:
                state[f] = int(state[f])
            except (TypeError, ValueError):
                raise SourceError(f"field {f}={state[f]!r} is not a number",
                                  retry_after=m.get("poll_s", 30))
        if state.get("target_overs") is not None:
            state["target_overs"] = int(state["target_overs"])
        state["complete"] = bool(state.get("complete"))
        state.setdefault("note", "")
        state["note"] = state["note"] or ""
        return state
