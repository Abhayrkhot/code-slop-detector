"""Check the running slopdet service against the offline evaluation, and time it.

1. Agreement: scans T-syn files (already canonical) through the service and compares the spans
   with the GPU predictions in data/preds/{model}_t_syn.jsonl, then scores both against the
   injected gold spans. The service runs fp32 on CPU and the GPU run used bf16, so a few
   probabilities near the threshold can land on the other side.
2. Latency: one request per file for held-out human files of different lengths, timed at the
   client (ruff canonicalization, tagging and HTTP included), for the whole file and for a
   hook-style request that asks only about three changed lines in the middle of the file.

    uv run python scripts/serve_check.py --url http://127.0.0.1:8765 --n 300
writes results/serve/check.json
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path

import orjson

from slopdet.client import health, scan
from slopdet.labels import MODEL_TARGETS
from slopdet.metrics import evaluate
from slopdet.schema import Sample, Span, read_jsonl

BINS = [(1, 100), (101, 200), (201, 300), (301, 1000)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--model", default="m6_main")
    ap.add_argument("--n", type=int, default=300, help="T-syn files for the agreement check")
    ap.add_argument("--per-bin", type=int, default=15, help="files per length bin for latency")
    ap.add_argument("--out", default="results/serve/check.json")
    args = ap.parse_args()
    rng = random.Random(0)
    info = health(args.url)

    gold = rng.sample(list(read_jsonl("data/injected/injected_test.jsonl")), args.n)
    ids = {g.id for g in gold}
    offline = {p.id: p for p in read_jsonl(f"data/preds/{args.model}_t_syn.jsonl") if p.id in ids}
    t0 = time.perf_counter()
    served_raw = scan(args.url, [(g.id, g.code) for g in gold])
    agree_s = time.perf_counter() - t0
    served = [
        Sample(
            g.id,
            g.code,
            [Span(s["start"], s["end"], s["label"], s["score"], "tagger") for s in r["spans"]],
        )
        for g, r in zip(gold, served_raw, strict=True)
    ]

    def key(p: Sample) -> set[tuple[int, int, str]]:
        return {(s.start, s.end, s.label) for s in p.spans}

    same = sum(key(s) == key(offline[s.id]) for s in served)
    n_served = sum(len(s.spans) for s in served)
    n_offline = sum(len(offline[g.id].spans) for g in gold)
    common = sum(len(key(s) & key(offline[s.id])) for s in served)
    f1_served = evaluate(gold, served, labels=MODEL_TARGETS, n_boot=0)["span_macro_f1"]
    f1_offline = evaluate(gold, [offline[g.id] for g in gold], labels=MODEL_TARGETS, n_boot=0)[
        "span_macro_f1"
    ]
    lines = sum(len(g.code.splitlines()) for g in gold)
    report = {
        "service": info,
        "agreement": {
            "files": len(gold),
            "lines": lines,
            "files_identical": same,
            "files_identical_share": round(same / len(gold), 4),
            "spans_served": n_served,
            "spans_offline": n_offline,
            "spans_in_both": common,
            "span_macro_f1_served": f1_served,
            "span_macro_f1_offline": f1_offline,
            "seconds": round(agree_s, 1),
            "lines_per_s": round(lines / agree_s),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")
    print(orjson.dumps(report["agreement"]).decode(), flush=True)

    human = list(read_jsonl("data/real/judged/human_test.jsonl"))
    rng.shuffle(human)
    latency = []
    for lo, hi in BINS:
        pick = [h for h in human if lo <= len(h.code.splitlines()) <= hi][: args.per_bin]
        if not pick:
            continue
        whole, part = [], []
        for h in pick:
            n = len(h.code.splitlines())
            t = time.perf_counter()
            scan(args.url, [(h.id, h.code)])
            whole.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            scan(args.url, [(h.id, h.code)], [{n // 2 - 1, n // 2, n // 2 + 1}])
            part.append((time.perf_counter() - t) * 1000)
        row = {
            "lines": f"{lo}-{hi}",
            "files": len(pick),
            "median_lines": int(statistics.median([len(h.code.splitlines()) for h in pick])),
            "whole_file_median_ms": round(statistics.median(whole)),
            "whole_file_max_ms": round(max(whole)),
            "three_changed_lines_median_ms": round(statistics.median(part)),
            "three_changed_lines_max_ms": round(max(part)),
        }
        print(orjson.dumps(row).decode(), flush=True)
        latency.append(row)

    report["latency_single_file"] = latency
    out.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2) + b"\n")


if __name__ == "__main__":
    main()
