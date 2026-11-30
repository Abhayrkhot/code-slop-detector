"""Pick functions in a canonical file that a pattern can be injected into."""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass

from slopdet.labels import MODEL_TARGETS
from slopdet.rules.ast_rules import ASSERTISH, RAISES, call_name

MIN_LINES, MAX_LINES = 4, 60
# Calls whose hand-written replacements are typical reinventions.
STDLIB_CALLS = frozenset(
    [
        "max",
        "min",
        "sum",
        "any",
        "all",
        "sorted",
        "reversed",
        "enumerate",
        "zip",
        "join",
        "Counter",
        "defaultdict",
        "chain",
        "startswith",
        "endswith",
        "setdefault",
        "extend",
        "deepcopy",
        "isdigit",
        "dumps",
        "loads",
    ]
)
INJECTABLE = tuple(lab for lab in MODEL_TARGETS)  # hallucinated-import is rule-only


@dataclass(frozen=True)
class Target:
    start: int  # 1-based, inclusive, starts at the first decorator
    end: int
    name: str
    kind: str  # function | method | test
    cls: str | None
    indent: str
    calls: tuple[str, ...]
    has_assertions: bool

    def lines(self) -> int:
        return self.end - self.start + 1


def _parse(code: str) -> ast.Module | None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _has_assertions(fn: ast.AST) -> bool:
    for n in ast.walk(fn):
        if isinstance(n, ast.Assert):
            return True
        if isinstance(n, ast.Call) and (ASSERTISH.match(call_name(n)) or call_name(n) in RAISES):
            return True
    return False


def find_targets(code: str, path: str = "") -> list[Target]:
    tree = _parse(code)
    if tree is None:
        return []
    lines = code.splitlines()
    test_file = "test" in path.lower().split("/")[-1] or "/tests/" in f"/{path.lower()}"
    out: list[Target] = []

    def add(fn: ast.FunctionDef | ast.AsyncFunctionDef, cls: str | None) -> None:
        start = min([d.lineno for d in fn.decorator_list] + [fn.lineno])
        end = fn.end_lineno or fn.lineno
        if not MIN_LINES <= end - start + 1 <= MAX_LINES:
            return
        line = lines[fn.lineno - 1]
        indent = line[: len(line) - len(line.lstrip())]
        is_test = fn.name.startswith("test") and (test_file or (cls or "").startswith("Test"))
        kind = "test" if is_test else ("method" if cls else "function")
        calls = tuple(
            sorted({call_name(n) for n in ast.walk(fn) if isinstance(n, ast.Call)} & STDLIB_CALLS)
        )
        out.append(Target(start, end, fn.name, kind, cls, indent, calls, _has_assertions(fn)))

    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            add(node, None)
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef):
                    add(sub, node.name)
    return out


def eligible_labels(t: Target) -> list[str]:
    if t.kind == "test":
        labs = ["restating-comment", "log-noise", "verbose-logic", "dead-code", "placeholder"]
        if t.has_assertions:
            labs.append("hollow-test")
        return labs
    return [lab for lab in INJECTABLE if lab != "hollow-test"]
