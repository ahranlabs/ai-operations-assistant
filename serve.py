"""
Local chat page for the operations assistant.

    py serve.py            opens http://127.0.0.1:8765 in your browser

It listens on 127.0.0.1, so only this computer can reach it. Every answer is a live
AI model call, so choose the provider in settings.json and save its API key first with
py api_key.py save  (see README).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import ai_provider as ai
from assistant import Assistant

WEB = Path(__file__).parent / "web"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
MAX_BODY = 4096


def make_handler(bot: Assistant):
    class Handler(BaseHTTPRequestHandler):
        server_version = "OpsAssistant/1.0"

        def do_GET(self):
            if self.path == "/api/info":
                roles = {key: role["label"] for key, role in bot.settings["roles"].items()}
                return self.send_json(200, {"company": bot.settings["company"], "roles": roles})
            if self.path in STATIC:
                name, kind = STATIC[self.path]
                return self.send_bytes(200, (WEB / name).read_bytes(), kind)
            self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/ask":
                return self.send_json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                return self.send_json(413, {"error": "send a question of up to 500 characters"})
            try:
                body = json.loads(self.rfile.read(length))
                question, role = str(body["question"]), str(body.get("role", "associate"))
            except (ValueError, KeyError, TypeError):
                return self.send_json(400, {"error": "send JSON with a question and a role"})
            if role not in bot.settings["roles"] or not question.strip():
                return self.send_json(400, {"error": "unknown role or empty question"})
            try:
                result = bot.ask(question, role)
            except Exception as exc:  # keep the page usable and show what went wrong
                return self.send_json(500, {"error": f"Something went wrong: {exc}"})
            self.send_json(200, asdict(result))

        def send_json(self, status: int, payload: dict) -> None:
            self.send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

        def send_bytes(self, status: int, data: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):  # only questions, not every file request
            if self.command == "POST":
                sys.stderr.write(f"  {self.log_date_time_string()}  {fmt % args}\n")

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the operations assistant's chat page on this computer.")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--provider", help="AI provider for this run (default from settings.json)")
    p.add_argument("--model", help="model for this run (default from settings.json)")
    p.add_argument("--effort", help="reasoning effort, for models that take one (such as low, medium or high)")
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    a = p.parse_args(argv)
    bot = Assistant(provider=a.provider, model=a.model, effort=a.effort)
    if bot.setup_problem:
        print(f"Note: {bot.setup_problem} Until then, questions that need the AI model will fail.")
    elif not ai.has_key(bot.choice.provider):
        print("Note: no API key found, so questions will fail until one is saved: py api_key.py save (see README).")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(bot))
    url = f"http://127.0.0.1:{a.port}"
    print(f"Operations assistant running at {url}. Press Ctrl+C to stop.")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, args=[url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
