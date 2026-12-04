"""Serve Picker locally or behind a hosted HTTPS proxy."""
import argparse
import getpass
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import urlsplit
import webbrowser

import requests

from picker.agent import _call_anthropic, build_prompt, parse_json, validate
from picker.data import load_market
from picker.expanded import ExpandedMarket
from picker.live_batch import LiveBatch

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = "claude-haiku-5-5"
MAX_BODY_BYTES = 16_384
LIVE_RESEARCH = (ROOT / "prompts" / "live_research.txt").read_text(encoding="utf-8").strip()


def map_take(key, take, date, model, universe, eligible_by_date, stock_eligible, expanded, weeks):
    eligible = eligible_by_date[date]
    prompt = build_prompt(take, date, universe, eligible).replace("You are TakeLab", "You are Picker", 1)
    prompt += "\n\n" + LIVE_RESEARCH
    prompt += ("\nThe spotlight comparator is the obvious listed equity exposure. Use individual stocks "
               "for spotlight, from the same eligible universe. Do not select a weak or unrelated comparator. "
               "ETFs may be considered for the mapped portfolio when materially relevant.")
    answer, _ = _call_anthropic(prompt, model, max_tokens=6500, api_key=key, temperature=None)
    raw = parse_json(answer)
    extensions = {}
    if raw.get("research_status") == "insufficient":
        if not isinstance(raw.get("reason"), str) or not raw["reason"].strip():
            raise ValueError("Missing explanation for insufficient coverage")
    else:
        spotlight = stock_eligible[date]
        names = (str(t).strip().upper() for t in raw.get("spotlight", []))
        canonical = (t if t in spotlight else t.replace(".", "-") for t in names)
        raw["spotlight"] = [t for t in dict.fromkeys(canonical) if t in spotlight]
        thesis = validate(raw, "live-take", date, eligible)
        extensions = expanded.selected(thesis.tickers() + thesis.spotlight, date, weeks)
    return {"answer":raw, "model":model, "extensions":extensions, "eligible_count":len(eligible)}


def make_handler(api_key, html, eligible_by_date, mapper, batch, browser_key=False, public_origin=None):
    hosted = public_origin is not None
    hosted_slots = BoundedSemaphore(2) if hosted else None
    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def reply(self, status, result):
            self.send_content(status, json.dumps(result, allow_nan=False).encode(), "application/json")

        def trusted_host(self):
            return self.headers.get("Host") == urlsplit(self.allowed_origin()).netloc

        def allowed_origin(self):
            return public_origin or f"http://127.0.0.1:{self.server.server_port}"

        def log_request(self, code="-", size="-"):
            if not hosted and (self.path != "/api/batch" or self.command != "GET" or code != 200):
                super().log_request(code, size)

        def do_GET(self):
            if hosted and self.path == "/healthz":
                self.reply(200, {"status": "ok"})
            elif not self.trusted_host():
                self.reply(403, {"error": "Open Picker at its configured address."})
            elif self.path == "/":
                self.send_content(200, html, "text/html; charset=utf-8")
            elif self.path == "/api/batch" and batch is not None:
                self.reply(200, {"report": batch.snapshot()})
            else:
                self.reply(404, {"error": "Page not found."})

        def do_POST(self):
            if (
                not self.trusted_host()
                or self.headers.get("Origin") != self.allowed_origin()
            ):
                self.reply(403, {"error": "Open Picker at its configured address."})
                return
            if self.path != "/api/map" and (self.path != "/api/batch" or batch is None):
                self.reply(404, {"error": "Endpoint not found."})
                return
            is_batch = self.path == "/api/batch"
            try:
                size = int(self.headers.get("Content-Length", 0))
                if self.headers.get_content_type() != "application/json" or not 1 <= size <= MAX_BODY_BYTES:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                date = data["as_of"]
                text = "" if is_batch else data["take"].strip()
                if date not in eligible_by_date or (is_batch and date not in batch.dates) or (not is_batch and not 1 <= len(text) <= 1500):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                message = "Choose a listed start date." if is_batch else "Enter a take of up to 1,500 characters and choose a listed date."
                self.reply(400, {"error": message})
                return
            key = api_key
            if browser_key or is_batch:
                value = data.get("api_key")
                key = value.strip() if isinstance(value, str) else ""
                if not key or len(key) > 1024 or not key.isascii() or any(c.isspace() for c in key):
                    self.reply(400, {"error": "Paste your Claude Console API key to map this portfolio."})
                    return
            if is_batch:
                try:
                    self.reply(202, {"report": batch.start(key, date)})
                except RuntimeError as error:
                    self.reply(409, {"error": str(error)})
                return
            if hosted_slots is not None and not hosted_slots.acquire(blocking=False):
                self.reply(503, {"error": "Picker is handling other requests. Try again shortly."})
                return
            try:
                self.reply(200, mapper(key, {"author":"a Picker user","text":text}, date))
            except requests.HTTPError as error:
                status = error.response.status_code
                message = {
                    400: "Claude rejected the request. Check API credits and the selected model.",
                    401: "Claude rejected this API key. Check your Claude Console key and try again.",
                    403: "This key does not have permission to use the configured Claude model.",
                    404: "The configured Claude model is unavailable for this account.",
                    429: "Claude’s API rate limit was reached. Try again shortly.",
                }.get(status, "Claude is temporarily unavailable. Try again shortly.")
                self.reply(502, {"error": message})
            except requests.RequestException:
                self.reply(502, {"error": "Picker could not reach Claude. Check your internet connection and retry."})
            except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
                self.reply(502, {"error": "Claude did not return a usable portfolio. Try rephrasing the take."})
            finally:
                if hosted_slots is not None:
                    hosted_slots.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("PICKER_MODEL", DEFAULT_MODEL))
    parser.add_argument("--port", type=int)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--browser-key", action="store_true")
    parser.add_argument("--hosted", action="store_true", help="Run behind a public HTTPS proxy with per-request keys")
    args = parser.parse_args()
    public_origin = None
    bind = "127.0.0.1"
    if args.hosted:
        location = urlsplit(os.environ.get("PICKER_PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL", ""))
        if (location.scheme != "https" or not location.hostname or location.username or location.password
                or location.path not in ("", "/") or location.query or location.fragment):
            parser.error("Set PICKER_PUBLIC_URL to the hosted HTTPS origin.")
        public_origin = f"https://{location.netloc}"
        bind = "0.0.0.0"
        args.browser_key = args.no_browser = True
    port = args.port if args.port is not None else int(os.environ.get("PORT", "10000")) if args.hosted else 8765
    apk = None
    if not args.browser_key:
        apk = (os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("Paste your Claude API key, then press Enter: ")).strip()
    if not args.browser_key and not apk:
        parser.error("A Claude API key is required.")
    html_path = ROOT / "outputs" / "picker_app.html"
    if not html_path.is_file():
        parser.error("Run python run_all.py to generate the app, or re-extract the original distribution.")
    html = html_path.read_bytes().replace(b"<head>", b"<head><script>window.__PICKER_LOCAL__=true;</script>", 1)
    if args.hosted:
        html = html.replace(b"<head>", b"<head><script>window.__PICKER_HOSTED__=true;</script>", 1)
    if args.browser_key:
        space = json.loads((ROOT / "data" / "takes.json").read_text())["takes"][0]["text"]
        js = json.dumps(space).replace("<", "\\u003c").encode()
        html = html.replace(b"<head>", b"<head><script>window.__PICKER_BROWSER_KEY__=true;window.__PICKER_SPACE__=" + js + b";</script>", 1)
    market = load_market(keep_current_week=False)
    spec = json.loads((ROOT / "data" / "takes.json").read_text())
    dates = ["2025-04-14", *spec["as_of_dates"]]
    weeks = [d.date().isoformat() for d in market.prices.index]
    expanded_path = ROOT / "data" / "expanded_us.json.gz"
    if not expanded_path.is_file():
        parser.error("The expanded market snapshot is missing. Re-extract the full Picker ZIP.")
    expanded = ExpandedMarket.load(expanded_path, dates)
    if any(not expanded.eligible[date] for date in dates):
        parser.error("The expanded market snapshot has no eligible additions for a study date. Re-extract the full Picker ZIP.")
    universe = expanded.universe(market.universe)
    eligible = {date: sorted(set(market.eligible_universe(date)) | expanded.eligible[date]) for date in dates}
    stock_eligible = {date: {t for t in tickers if universe.loc[t, "asset_class"] == "stock"} for date, tickers in eligible.items()}
    coverage = {date: {"total": len(tickers), "stocks": len(stock_eligible[date]),
                       "etfs": len(tickers) - len(stock_eligible[date]), "added": len(expanded.eligible[date])}
                for date, tickers in eligible.items()}
    html = html.replace(b"<head>", b"<head><script>window.__PICKER_COVERAGE__=" + json.dumps(coverage).encode() + b";</script>", 1)
    def mapper(key, take, date):
        return map_take(key,take,date,args.model,universe,eligible,stock_eligible,expanded,weeks)

    batch = None if args.hosted else LiveBatch(ROOT / "outputs" / "live_batch_results.json", dates, spec["takes"],
                                                mapper, market, eligible, args.model)
    handler = make_handler(apk, html, eligible, mapper, batch, args.browser_key, public_origin)
    with ThreadingHTTPServer((bind, port), handler) as server:
        url = f"{public_origin}/" if public_origin else f"http://127.0.0.1:{server.server_port}/"
        print(f"Picker is ready at {url} using {args.model}. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(f"{url}#research" if args.browser_key else f"{url}#write")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
