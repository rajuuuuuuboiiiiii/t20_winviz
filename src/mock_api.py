"""A local stand-in for a live cricket API, for testing the client offline.

It serves a Cricsheet match through HTTP, one delivery further on each request,
in a MADE-UP response shape (not any real provider's). It also misbehaves on
purpose, so the client's error handling runs for real:
    every 7th request  -> HTTP 429 with Retry-After: 1
    request 20         -> the 'overs' field is missing
    wrong ?apikey=     -> HTTP 401 (only if MOCK_API_KEY is set)

Usage (from the repo root), in one terminal:
    python -m src.mock_api data/raw/ipl/1426274.json --port 8765
then point the client at config/live_mapping_mock.json (see docs/phase8_live.md).
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from src.live_sources import ReplaySource


def make_handler(source: ReplaySource):
    state = {"requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, headers=None):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if not url.path.startswith("/v1/match/"):
                return self._send(404, {"status": "error", "reason": "unknown endpoint"})
            key = os.environ.get("MOCK_API_KEY")
            if key and parse_qs(url.query).get("apikey", [""])[0] != key:
                return self._send(401, {"status": "error", "reason": "bad api key"})
            state["requests"] += 1
            n = state["requests"]
            if n % 7 == 0:
                return self._send(429, {"status": "error", "reason": "slow down"},
                                  {"Retry-After": "1"})
            s = source.fetch()
            balls = s["legal_balls"]
            score = {"runs": s["runs"], "wkts": s["wickets"], "overs": f"{balls // 6}.{balls % 6}"}
            if n == 20:
                del score["overs"]
            self._send(200, {"status": "ok", "match": {
                "id": s["match_id"], "finished": s["complete"], "updated": s["provider_time"],
                "batting": {"team": s["batting_team"], "innings": s["innings"]},
                "target": {"runs": s["target_runs"], "overs": s["target_overs"]},
                "score": score, "last_event": s["note"]}})

        def log_message(self, *args):   # keep the terminal quiet
            pass

    return Handler


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("match_json")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port),
                                 make_handler(ReplaySource(args.match_json)))
    print(f"mock API on http://127.0.0.1:{args.port}/v1/match/<id>  (Ctrl+C to stop)")
    server.serve_forever()
