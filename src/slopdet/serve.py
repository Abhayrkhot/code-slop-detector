"""Serve the line tagger over HTTP, so a git hook can check files without loading the model.

A model directory comes from `slopdet export`: `model.pt` (weights, labels, operating threshold,
encoder config) and `tokenizer/`, so serving needs no network. Each file is canonicalized with
ruff as in training, tagged, and its spans mapped back to the caller's line numbers.

    slopdet serve models/m6_main --host 127.0.0.1 --port 8765
    GET  /health  -> {"ok": true, "model": "m6_main", "threshold": 0.94, "labels": [...]}
    POST /scan    {"files": [{"path": "a.py", "code": "...", "lines": [12, 13]}]}
                  -> {"files": [{"path": "a.py", "spans": [{"start", "end", "label", "score"}]}],
                      "ms": 412.0, "model": ..., "threshold": ...}

"lines" is optional: when given, only the token windows holding those lines (the caller's line
numbers) are tagged, which is what the pre-commit hook needs and costs one window per edited
region instead of the whole file. A file ruff cannot parse comes back as
{"path": ..., "error": "cannot parse"}.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

MAX_BODY = 8 * 1024 * 1024
MAX_FILES = 256


def export(ckpt: str | Path, out_dir: str | Path, threshold: float | None = None) -> Path:
    """Write a self-contained serving directory from a training checkpoint."""
    import torch
    from transformers import AutoTokenizer

    src = torch.load(ckpt, map_location="cpu", weights_only=False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": src["state_dict"],
            "encoder_config": src["encoder_config"],
            "labels": src["labels"],
            "threshold": float(src["threshold"] if threshold is None else threshold),
            "max_len": int(src["config"]["max_len"]),
            "base_model": src["config"]["model"],
            "name": out.name,
        },
        out / "model.pt",
    )
    AutoTokenizer.from_pretrained(src["config"]["model"]).save_pretrained(out / "tokenizer")
    return out


class Scanner:
    """The tagger on CPU (fp32), loaded once. Calls are serialized: one forward pass at a time
    already uses every thread torch is given."""

    def __init__(self, model_dir: str | Path, threads: int = 0, batch_tokens: int = 16384):
        import torch
        from transformers import AutoConfig, AutoTokenizer

        from slopdet.tagger.data import LABELS
        from slopdet.tagger.model import LineTagger

        if threads:
            torch.set_num_threads(threads)
        d = Path(model_dir)
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        if list(ck["labels"]) != list(LABELS):
            raise ValueError(f"{d}: labels {ck['labels']} do not match this code's {LABELS}")
        enc = dict(ck["encoder_config"])
        config = AutoConfig.for_model(enc.pop("model_type"), **enc)
        model = LineTagger.from_config(config, len(LABELS))
        model.load_state_dict(ck["state_dict"])
        self.model = model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(d / "tokenizer")
        self.threshold = float(ck["threshold"])
        self.max_len = int(ck["max_len"])
        self.name = str(ck.get("name") or d.name)
        self.labels = list(LABELS)
        self.batch_tokens = batch_tokens
        self._lock = threading.Lock()

    def info(self) -> dict[str, Any]:
        return {"model": self.name, "threshold": self.threshold, "labels": self.labels}

    def scan(
        self, codes: list[str], lines: list[set[int] | None] | None = None
    ) -> list[dict[str, Any]]:
        import torch

        from slopdet.canon import format_sources, line_map
        from slopdet.schema import Sample
        from slopdet.tagger.train import line_probs, spans_at

        canon = format_sources(codes)
        maps = [None if c is None else line_map(o, c) for o, c in zip(codes, canon, strict=True)]
        wanted: dict[str, set[int]] = {}  # sample id -> canonical lines whose windows to run
        for i, m in enumerate(maps):
            want = None if lines is None else lines[i]
            if m is not None and want is not None:
                wanted[str(i)] = {c for c, o in m.items() if o in want}
        samples = [Sample(id=str(i), code=c) for i, c in enumerate(canon) if c is not None]
        samples = [s for s in samples if wanted.get(s.id) != set()]
        probs: dict[str, dict[int, list[float]]] = {}
        if samples:
            with self._lock, torch.inference_mode():
                probs = line_probs(
                    self.model,
                    self.tokenizer,
                    samples,
                    self.max_len,
                    self.batch_tokens,
                    False,
                    keep=lambda s: wanted.get(s.id),
                )
        out: list[dict[str, Any]] = []
        for i, (c, m) in enumerate(zip(canon, maps, strict=True)):
            if c is None or m is None:
                out.append({"error": "cannot parse"})
                continue
            spans = []
            for s in spans_at(probs.get(str(i), {}), c, self.threshold):
                a = m.get(s.start, s.start)
                spans.append(
                    {
                        "start": a,
                        "end": max(m.get(s.end, s.end), a),
                        "label": s.label,
                        "score": round(s.score, 4),
                    }
                )
            spans.sort(key=lambda d: (d["start"], d["end"], d["label"]))
            out.append({"spans": spans})
        return out


class _Scans(Protocol):
    name: str

    def info(self) -> dict[str, Any]: ...

    def scan(
        self, codes: list[str], lines: list[set[int] | None] | None = None
    ) -> list[dict[str, Any]]: ...


class _Handler(BaseHTTPRequestHandler):
    scanner: _Scans
    server_version = "slopdet"

    def _send(self, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self._send(200, {"ok": True, **self.scanner.info()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/scan":
            self._send(404, {"error": "not found"})
            return
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BODY:
            self._send(413, {"error": f"body must be 1 to {MAX_BODY} bytes"})
            return
        try:
            files = json.loads(self.rfile.read(n))["files"]
            ok = isinstance(files, list) and 0 < len(files) <= MAX_FILES
            ok = ok and all(
                isinstance(f, dict)
                and isinstance(f.get("path"), str)
                and isinstance(f.get("code"), str)
                and (
                    f.get("lines") is None
                    or (
                        isinstance(f["lines"], list) and all(isinstance(x, int) for x in f["lines"])
                    )
                )
                for f in files
            )
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            self._send(
                400, {"error": f"expected {{'files': [{{'path', 'code'}}]}}, 1 to {MAX_FILES}"}
            )
            return
        t0 = time.perf_counter()
        wanted = [None if f.get("lines") is None else set(f["lines"]) for f in files]
        results = self.scanner.scan([f["code"] for f in files], wanted)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        lines = sum(f["code"].count("\n") + 1 for f in files)
        part = sum(len(w) for w in wanted if w is not None)
        print(
            f"scan files={len(files)} lines={lines} changed={part} ms={ms}",
            file=sys.stderr,
            flush=True,
        )
        self._send(
            200,
            {
                "files": [{"path": f["path"], **r} for f, r in zip(files, results, strict=True)],
                "ms": ms,
                **self.scanner.info(),
            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        pass  # one line per scan is printed above; health checks stay quiet


def make_server(scanner: _Scans, host: str, port: int) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"scanner": scanner})
    return ThreadingHTTPServer((host, port), handler)


def serve(scanner: _Scans, hosts: list[str], port: int, retry_s: float = 10.0) -> None:
    """Serve on every host. An address that cannot be bound yet (Tailscale still starting at
    boot) is retried in the background while the others serve."""

    def run(host: str) -> None:
        while True:
            try:
                httpd = make_server(scanner, host, port)
            except OSError as e:
                print(f"cannot bind {host}:{port} ({e}); retrying in {retry_s:.0f}s", flush=True)
                time.sleep(retry_s)
                continue
            print(f"serving {scanner.name} on http://{host}:{port}", flush=True)
            httpd.serve_forever()

    threads = [threading.Thread(target=run, args=(h,), daemon=True) for h in hosts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
