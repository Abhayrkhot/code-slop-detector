"""LLM judge (M4, baseline B1): label slop spans in a file with a large open-weight model.

The judge sees the taxonomy and the file with numbered lines and answers with JSON spans.
Responses are parsed defensively (reasoning models may emit analysis text before the answer).
"""

from __future__ import annotations

import re
from typing import Any

import orjson

from slopdet.labels import BY_ID, MODEL_TARGETS
from slopdet.schema import Span

JUDGE_LABELS = MODEL_TARGETS  # hallucinated-import stays rule-only

DEFINITIONS = {
    "restating-comment": "A comment or docstring that only narrates what the adjacent code already says. Not slop: comments that explain why, units, invariants, edge cases, links.",
    "needless-abstraction": "A function, class or layer that adds indirection without behavior: pass-through wrappers, classes holding no state beyond one method's needs, single-implementation factories/managers, config objects wrapping one value. Mark the def/class header line.",
    "defensive-redundancy": "Checks that cannot fail given the surrounding code, or that repeat validation already done (e.g. `if x is not None` right after assigning a non-None value, `if len(xs) > 0` before a loop). Not slop: validating external input at a public boundary.",
    "silent-fallback": "Code that hides failure: broad except that passes, returns a default, or logs and carries on; defaults that mask a missing required value. Mark the except line through its handler body. Not slop: narrow exceptions handled on purpose.",
    "hollow-test": "A test that cannot catch a regression: no assertion, assert True, asserting only existence or type, asserting a mock's own configured return value, mocking the unit under test, swallowing failures.",
    "reinvented-stdlib": "Hand-written code that duplicates a builtin or standard-library function (manual max/sum/any loops, own join/flatten/counter). Not slop: custom versions with different semantics.",
    "verbose-logic": "A roundabout way to write something simple: if c: return True else: return False, == True, range(len(xs)) indexing, assign-then-return temporaries, manual loops for simple comprehensions. Clear cases only, not style preferences.",
    "log-noise": "Logging or printing that narrates routine steps or decorates output: emoji, banners, 'Starting X'/'Successfully did X' around trivial work, dumping variables, leftover debug prints.",
    "dead-code": "Unused imports, variables or parameters, unreachable statements, commented-out code.",
    "placeholder": "Stub or unfinished code: pass/.../NotImplementedError bodies outside abstract methods, TODO/FIXME without an issue reference, 'in a real implementation', 'for now', dummy data.",
}

NOT_SLOP = (
    "Not slop (do not label): comments that explain why, units, invariants or edge cases; "
    "section-header comments; docstrings of public functions that document behavior, raised "
    "errors or non-obvious parameters; narrow exceptions handled on purpose (e.g. `except "
    "KeyError: return default` for an optional key); validation of external input at an API "
    "boundary; prints that are a script's intended output; ordinary assignments and calls; "
    "style preferences."
)

SYSTEM = (
    'You are a meticulous senior Python reviewer. You label low-quality patterns ("slop") '
    "in code, line by line, using a fixed taxonomy. Label only clear instances; most lines "
    "are fine, and a file may have no slop at all. Label the pattern, not who wrote it."
)


def build_messages(code: str) -> list[dict[str, str]]:
    labels = "\n".join(f"- {lab}: {DEFINITIONS[lab]}" for lab in JUDGE_LABELS)
    numbered = "\n".join(f"{i:4d} | {ln}" for i, ln in enumerate(code.splitlines(), 1))
    user = (
        f"Taxonomy:\n{labels}\n\n"
        "Span rule: mark the smallest set of lines a reviewer would point at (comment lines; "
        "condition lines of checks; except line through handler body; def/class header lines "
        "for abstractions and whole-test problems; the statement lines otherwise).\n\n"
        f"{NOT_SLOP}\n\n"
        "Answer with only a JSON array, one object per instance: "
        '{"start": <line>, "end": <line>, "label": "<label>", "confidence": <1-3>}. '
        "Confidence 3: a strict reviewer would certainly flag it in code review; 2: likely; "
        "1: borderline. Leave out cases you would not raise in a real review. "
        "Use [] if there is no slop.\n\n"
        f"Code:\n{numbered}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_FINAL = re.compile(r"(?:assistantfinal|<\|channel\|>final<\|message\|>)", re.IGNORECASE)
# An array of flat objects. Text between objects may not hold braces: if it could, the two
# alternatives would overlap and long answers with stray braces would backtrack exponentially.
_ARRAY = re.compile(r"\[[^\[\]{}]*(?:\{[^{}]*\}[^\[\]{}]*)*\]", re.DOTALL)


def parse_spans(text: str, n_lines: int, source: str = "judge") -> list[Span] | None:
    """Spans from a judge answer; None when no JSON array can be found."""
    parts = _FINAL.split(text)
    answer = parts[-1] if len(parts) > 1 else text
    arrays = _ARRAY.findall(answer)
    if not arrays:
        return None
    try:
        items: Any = orjson.loads(arrays[-1])
    except orjson.JSONDecodeError:
        return None
    if not isinstance(items, list):
        return None
    out: list[Span] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        lab = it.get("label")
        try:
            start = int(it["start"])
            end = int(it.get("end", start))
        except (KeyError, TypeError, ValueError):
            continue
        if lab not in BY_ID or lab not in JUDGE_LABELS:
            continue
        start, end = max(1, start), min(n_lines, max(start, end))
        if start > n_lines:
            continue
        try:
            conf = min(3, max(1, int(it.get("confidence", 2))))
        except (TypeError, ValueError):
            conf = 2
        out.append(Span(start, end, lab, score=round(conf / 3, 4), source=source))
    return out
