"""Score the tagger, B0 (rules) and B1 (the gpt-oss judge) against the gold set: the primary
metric in docs/protocol.md. Run once, when the pre-registered gold size is reached (amendment
2026-12-03b: every one of the 1,500 files answered); it refuses to run before that.

    uv run python scripts/gold_eval.py --annotator NAME [--model m6_main]
reads data/gold (NAME's labeled files), data/preds/{model,b0}_{t_ai,t_human}.jsonl and the judged
test files; writes results/gold/eval_{model}.json. Judgment labels only.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import orjson

from slopdet.gold import TARGET, answered, gold_samples
from slopdet.labels import JUDGMENT
from slopdet.metrics import evaluate
from slopdet.schema import Sample, read_jsonl

JUDGED = ("data/real/judged/generated_test.jsonl", "data/real/judged/human_test.jsonl")


def by_id(
    paths: list[Path] | tuple[str, ...], ids: set[str], min_score: float = 0.0
) -> dict[str, Sample]:
    out = {}
    for p in paths:
        for s in read_jsonl(p):
            if s.id in ids:
                keep = [sp for sp in s.spans if sp.score >= min_score - 1e-6]
                out[s.id] = Sample(s.id, s.code, keep, s.split, s.origin, s.meta)
    return out


def flag_rate(samples: list[Sample]) -> float:
    return round(
        sum(any(sp.label in JUDGMENT for sp in s.spans) for s in samples) / len(samples), 4
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--model", default="m6_main")
    ap.add_argument("--gold-dir", default="data/gold")
    ap.add_argument("--preds", default="data/preds")
    ap.add_argument("--out", default="results/gold")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    done = answered(args.gold_dir, args.annotator)
    if done < TARGET:
        raise SystemExit(
            f"{args.annotator} has answered {done} of the {TARGET} gold files; the protocol "
            "scores the gold set once, when all are done"
        )
    gold = gold_samples(args.gold_dir, args.annotator)
    ids = {g.id for g in gold}
    pred = Path(args.preds)
    systems = {
        args.model: by_id(
            [pred / f"{args.model}_t_ai.jsonl", pred / f"{args.model}_t_human.jsonl"], ids
        ),
        "B0": by_id([pred / "b0_t_ai.jsonl", pred / "b0_t_human.jsonl"], ids),
        "B1 (judge, confidence 3)": by_id(JUDGED, ids, min_score=1.0),
        "B1 (judge, confidence 2+)": by_id(JUDGED, ids, min_score=2 / 3),
    }
    report: dict[str, Any] = {"annotator": args.annotator, "model": args.model, "files": len(gold)}
    groups = {
        "all": gold,
        **{
            st: [g for g in gold if g.meta["stratum"] == st]
            for st in ("ai-seen", "ai-unseen", "human")
        },
    }
    for name, sys_preds in systems.items():
        block = {}
        for grp, gs in groups.items():
            if not gs:
                continue
            p = [sys_preds[g.id] for g in gs]
            ev = evaluate(gs, p, labels=JUDGMENT, n_boot=args.n_boot if grp == "all" else 0)
            block[grp] = {
                "files": len(gs),
                "span_macro_f1": ev["span_macro_f1"],
                "span_macro_f1_ci95": ev.get("span_macro_f1_ci95"),
                "line_macro_f1": ev["line_macro_f1"],
                "flag_rate": flag_rate(p),
                "gold_flag_rate": flag_rate(gs),
                "per_label_f1": {lab: ev["span"][lab]["f1"] for lab in JUDGMENT},
            }
        report[name] = block
    out = Path(args.out) / f"eval_{args.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(
        orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY) + b"\n"
    )
    print(
        f"| System | All | AI seen | AI unseen | Human | Flags files (gold {report[args.model]['all']['gold_flag_rate']}) |"
    )
    print("|---|---|---|---|---|---|")
    for name in systems:
        b = report[name]
        cells = [
            str(b[g]["span_macro_f1"]) if g in b else "-"
            for g in ("all", "ai-seen", "ai-unseen", "human")
        ]
        print(f"| {name} | {' | '.join(cells)} | {b['all']['flag_rate']} |")


if __name__ == "__main__":
    main()
