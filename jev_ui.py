"""
Local Web UI server for testing Jev-style single-pass decisions on Qwen4-35B-A3B.
Zero external dependencies (Python 3 stdlib + jev_client.py).
"""

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jev_client import JevClient

HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jev_ui.html")
RED_TEST_HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "red_button_test.html")


class JevUIHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stdout.write(f"[JevUI] {self.address_string()} - {fmt % args}\n")
        sys.stdout.flush()

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/red-button-test"):
            target_html = RED_TEST_HTML_PATH if parsed.path == "/red-button-test" else HTML_PATH
            with open(target_html, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/health":
            qs = urllib.parse.parse_qs(parsed.query)
            server = (qs.get("server") or ["http://127.0.0.1:8080"])[0].rstrip("/")
            try:
                with urllib.request.urlopen(f"{server}/health", timeout=2) as r:
                    health = json.loads(r.read().decode("utf-8"))
                info = {"ok": health.get("status") == "ok", "status": health.get("status")}
                try:
                    with urllib.request.urlopen(f"{server}/props", timeout=2) as rp:
                        props = json.loads(rp.read().decode("utf-8"))
                    info["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
                    info["vision"] = bool((props.get("modalities") or {}).get("vision"))
                except Exception:
                    pass
                self._send_json(200, info)
            except Exception as e:
                self._send_json(200, {"ok": False, "error": f"Offline ({type(e).__name__})"})
            return

        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/decide":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))

            server = (body.get("server") or "http://127.0.0.1:8080").strip()
            mode = body.get("mode", "boolean")
            state = body.get("state", "")
            question = body.get("question", "")
            images = body.get("images") or None

            client = JevClient(base_url=server)
            if mode == "boolean":
                res = client.decide_boolean(state=state, question=question, images=images)
            elif mode == "choice":
                options = body.get("options") or []
                res = client.decide_choice(state=state, question=question, options=options, images=images)
            elif mode == "rating":
                res = client.decide_rating(
                    state=state,
                    question=question,
                    min_val=int(body.get("min_val", 1)),
                    max_val=int(body.get("max_val", 5)),
                    rubric=body.get("rubric"),
                    images=images,
                )
            else:
                self._send_json(400, {"error": f"Unsupported mode: {mode}"})
                return

            self._send_json(200, res)
        except Exception as e:
            self._send_json(500, {"error": str(e)})


def main():
    parser = argparse.ArgumentParser(description="Jev Local Decision Studio UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    srv = ThreadingHTTPServer((args.host, args.port), JevUIHandler)
    print(f"Jev Decision Studio running at {url}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
