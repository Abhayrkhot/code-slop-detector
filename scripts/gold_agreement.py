"""Agreement between two annotators on the gold files both labeled (docs/protocol.md).

    uv run python scripts/gold_agreement.py ANNOTATOR_A ANNOTATOR_B
writes results/gold/agreement.json: span-overlap macro F1 with A as reference, and Cohen's kappa
at file level for "any slop" and for each label, on the first 100 files of the list (amendment
2026-12-03c). This is the practical ceiling for any model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import orjson

from slopdet.gold import AGREEMENT_FILES, agreement, gold_samples


def main(
    a: str, b: str, gold_dir: str = "data/gold", out: str = "results/gold/agreement.json"
) -> None:
    ref = gold_samples(gold_dir, a, AGREEMENT_FILES)
    other = gold_samples(gold_dir, b, AGREEMENT_FILES)
    report = {"reference": a, "other": b, **agreement(ref, other)}
    by_stratum = {}
    for st in ("ai-seen", "ai-unseen", "human"):
        sub = [s for s in ref if s.meta["stratum"] == st]
        res = agreement(sub, other, n_boot=0)
        by_stratum[st] = {k: res.get(k) for k in ("files", "span_macro_f1", "any_slop_kappa")}
    report["by_stratum"] = by_stratum
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    text = orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY)
    Path(out).write_bytes(text + b"\n")
    print(text.decode())


if __name__ == "__main__":
    main(*sys.argv[1:5])
