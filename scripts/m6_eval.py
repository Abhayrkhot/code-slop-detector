"""Score the tagger and B0 on the test sets in docs/protocol.md (Gold excepted: it needs M5).

- T-syn: injected test files. Gold is the injected spans only, so recall is the measure; a flag on
  slop that was already in the human file counts as a false positive here, which makes precision
  a lower bound. Adjacent injected lines of one label (gaps of blank lines only) form one span.
- T-ai-seen / T-ai-unseen: generated test files from training families / test-only families,
  against the judge's confidence-3 spans (silver: the two judges agree at only ~0.2 span F1).
- T-human: held-out human files. Flag rate (share of files with any judgment flag) plus the same
  silver comparison.

    uv run python scripts/m6_eval.py --model m6_main
reads data/preds/{model}_{set}.jsonl and data/preds/b0_{set}.jsonl, writes results/m6/{model}.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import orjson

from slopdet.labels import JUDGMENT, MODEL_TARGETS
from slopdet.metrics import evaluate
from slopdet.schema import Sample, Span, read_jsonl

CERTAIN = 1 - 1e-6


def merge_runs(sample: Sample) -> Sample:
    """Join same-label spans that touch or are separated only by blank lines."""
    blank = {i + 1 for i, ln in enumerate(sample.code.splitlines()) if not ln.strip()}
    by_label: dict[str, list[Span]] = defaultdict(list)
    for s in sample.spans:
        by_label[s.label].append(s)
    out: list[Span] = []
    for label, spans in by_label.items():
        spans.sort()
        cur = spans[0]
        for s in spans[1:]:
            if all(ln in blank for ln in range(cur.end + 1, s.start)):
                cur = Span(cur.start, max(cur.end, s.end), label, cur.score, cur.source)
            else:
                out.append(cur)
                cur = s
        out.append(cur)
    return Sample(sample.id, sample.code, sorted(out), sample.split, sample.origin, sample.meta)


def certain(sample: Sample) -> Sample:
    spans = [s for s in sample.spans if s.score >= CERTAIN]
    return Sample(sample.id, sample.code, spans, sample.split, sample.origin, sample.meta)


def flag_rate(preds: list[Sample]) -> float:
    judg = set(JUDGMENT)
    return round(sum(any(s.label in judg for s in p.spans) for p in preds) / len(preds), 4)


def summary(res: dict[str, Any]) -> dict[str, Any]:
    keep = ("n_files", "span_macro_f1", "span_macro_f1_ci95", "line_macro_f1", "file_auroc")
    out = {k: res.get(k) for k in keep}
    out["per_label"] = {
        lab: {k: v[k] for k in ("precision", "recall", "f1", "tp", "fn")}
        for lab, v in res["span"].items()
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="m6_main")
    ap.add_argument("--preds", default="data/preds")
    ap.add_argument("--out", default="results/m6")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    preds = Path(args.preds)

    gold_sets: dict[str, tuple[str, list[Sample]]] = {}
    syn = [merge_runs(s) for s in read_jsonl("data/injected/injected_test.jsonl")]
    gold_sets["T-syn"] = ("t_syn", syn)
    ai = [certain(s) for s in read_jsonl("data/real/judged/generated_test.jsonl")]
    gold_sets["T-ai-seen"] = ("t_ai", [s for s in ai if not s.meta.get("test_only_family")])
    gold_sets["T-ai-unseen"] = ("t_ai", [s for s in ai if s.meta.get("test_only_family")])
    human = [certain(s) for s in read_jsonl("data/real/judged/human_test.jsonl")]
    gold_sets["T-human"] = ("t_human", human)

    report: dict[str, Any] = {"model": args.model}
    for name, (stem, gold) in gold_sets.items():
        ids = {g.id for g in gold}
        block: dict[str, Any] = {}
        for who, path in (
            (args.model, preds / f"{args.model}_{stem}.jsonl"),
            ("B0", preds / f"b0_{stem}.jsonl"),
        ):
            p = [s for s in read_jsonl(path) if s.id in ids]
            labels = MODEL_TARGETS if name == "T-syn" else JUDGMENT
            res = evaluate(gold, p, labels=labels, n_boot=args.n_boot)
            row = summary(res)
            if name == "T-syn":
                judg = evaluate(gold, p, labels=JUDGMENT, n_boot=0)
                row["judgment_span_macro_f1"] = judg["span_macro_f1"]
                row["judgment_macro_recall"] = round(
                    sum(judg["span"][lab]["recall"] for lab in JUDGMENT) / len(JUDGMENT), 4
                )
            row["any_judgment_flag_rate"] = flag_rate(p)
            block[who] = row
        report[name] = block
    out = Path(args.out) / f"{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY))

    print(
        f"| Set | Files | {args.model} span macro F1 | B0 span macro F1 | "
        f"{args.model} flag rate | B0 flag rate |"
    )
    print("|---|---|---|---|---|---|")
    for name in gold_sets:
        m, b = report[name][args.model], report[name]["B0"]
        print(
            f"| {name} | {m['n_files']} | {m['span_macro_f1']} {m['span_macro_f1_ci95']} | "
            f"{b['span_macro_f1']} | {m['any_judgment_flag_rate']} | "
            f"{b['any_judgment_flag_rate']} |"
        )
    print("\nT-syn recall per label (model / B0):")
    for lab in MODEL_TARGETS:
        m = report["T-syn"][args.model]["per_label"][lab]
        b = report["T-syn"]["B0"]["per_label"][lab]
        print(
            f"  {lab:22s} {m['recall']:.3f} / {b['recall']:.3f}   (gold spans {m['tp'] + m['fn']})"
        )


if __name__ == "__main__":
    main()
