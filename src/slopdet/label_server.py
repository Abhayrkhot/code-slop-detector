"""The gold-set labeling tool: a small web app over a LabelStore (see slopdet.gold).

    slopdet label data/gold --host 127.0.0.1 --port 8766

The page shows one file at a time, as code with line numbers and nothing that hints where it came
from. Files are addressed by their position in the gold list, never by id.

    GET  /                          the app
    GET  /api/meta                  labels (key, help) and list length
    GET  /api/progress?a=NAME       how far NAME has got
    GET  /api/file?a=NAME&order=K   file K's code and NAME's labels for it, if any
    POST /api/save                  {"a", "order", "spans": [{start, end, label}], "status", "seconds"}
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any
from urllib.parse import parse_qs, urlparse

from slopdet.gold import LABEL_HELP, LabelStore
from slopdet.labels import JUDGMENT

MAX_BODY = 1024 * 1024


class _Handler(BaseHTTPRequestHandler):
    store: LabelStore
    page: bytes
    server_version = "slopdet-label"

    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: Any) -> None:
        self._send(status, json.dumps(obj).encode())

    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self._send(200, self.page, "text/html; charset=utf-8")
            elif url.path == "/api/meta":
                labels = [
                    {
                        "id": lab,
                        "key": str(i + 1),
                        "help": LABEL_HELP[lab][0],
                        "not": LABEL_HELP[lab][1],
                    }
                    for i, lab in enumerate(JUDGMENT)
                ]
                self._json(200, {"labels": labels, "total": len(self.store.rows)})
            elif url.path == "/api/progress":
                self._json(200, self.store.progress(q.get("a", "")))
            elif url.path == "/api/file":
                self._json(200, self.store.file(q.get("a", ""), int(q.get("order", "0"))))
            else:
                self._json(404, {"error": "not found"})
        except ValueError as e:
            self._json(400, {"error": str(e)})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/save":
            self._json(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BODY:
            self._json(413, {"error": "body too large or empty"})
            return
        try:
            req = json.loads(self.rfile.read(n))
            rec = self.store.save(
                str(req["a"]),
                int(req["order"]),
                list(req.get("spans", [])),
                str(req["status"]),
                float(req.get("seconds", 0.0)),
            )
        except (ValueError, KeyError, TypeError) as e:
            self._json(400, {"error": str(e)})
            return
        print(
            f"save a={rec['annotator']} order={rec['order']} status={rec['status']} "
            f"spans={len(rec['spans'])} s={rec['seconds']}",
            file=sys.stderr,
            flush=True,
        )
        self._json(
            200,
            {
                "saved": {k: rec[k] for k in ("order", "status", "spans")},
                "progress": self.store.progress(rec["annotator"]),
            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        pass  # saves are logged above


def make_server(store: LabelStore, host: str, port: int) -> ThreadingHTTPServer:
    page = resources.files("slopdet").joinpath("label_ui.html").read_bytes()
    handler = type("Handler", (_Handler,), {"store": store, "page": page})
    return ThreadingHTTPServer((host, port), handler)


def serve(store: LabelStore, hosts: list[str], port: int, retry_s: float = 10.0) -> None:
    def run(host: str) -> None:
        while True:
            try:
                httpd = make_server(store, host, port)
            except OSError as e:
                print(f"cannot bind {host}:{port} ({e}); retrying in {retry_s:.0f}s", flush=True)
                time.sleep(retry_s)
                continue
            print(f"labeling tool on http://{host}:{port} ({len(store.rows)} files)", flush=True)
            httpd.serve_forever()

    threads = [threading.Thread(target=run, args=(h,), daemon=True) for h in hosts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
