"""Splice a teacher rewrite into its file and turn the changed lines into labeled spans."""

from __future__ import annotations

import ast
import difflib
import re
import textwrap
import warnings
from collections.abc import Callable
from dataclasses import dataclass

from slopdet.rules.ast_rules import (
    ASSERTISH,
    RAISES,
    Ctx,
    _is_log_call,
    call_name,
    header,
    reraises_or_exits,
    stub_body,
    unreachable,
)
from slopdet.rules.comments import PLACEHOLDER_PHRASE, TODO, _comments
from slopdet.schema import Span

CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
PLACEHOLDER_WORDS = re.compile(
    r"\b(todo|fixme|real implementation|placeholder|dummy|simplif\w*|for now|later|mock|"
    r"hard-?coded|stub|not implemented|replace (this|with))\b",
    re.IGNORECASE,
)
# Max share of changed, non-blank lines that may fall outside the label's spans.
MAX_UNLABELED = {
    "needless-abstraction": 1.0,  # spans are headers only; the new class bodies are expected
    "reinvented-stdlib": 0.9,
    "verbose-logic": 1.0,
    "hollow-test": 0.9,
}
DEFAULT_MAX_UNLABELED = 0.6


class Reject(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class Injection:
    code: str
    spans: list[Span]
    changed: int
    unlabeled: int


def extract_code(text: str) -> str:
    blocks = CODE_BLOCK.findall(text)
    if blocks:
        return max(blocks, key=len)
    stripped = text.strip()
    if stripped.startswith(("def ", "async def ", "@", "class ", "import ", "from ")):
        return stripped + "\n"
    raise Reject("no_code_block")


def splice(original: str, start: int, end: int, indent: str, new_block: str) -> str:
    """Replace lines start..end (1-based, inclusive) with new_block indented to `indent`."""
    block = textwrap.dedent(new_block).strip("\n")
    new_lines = [(indent + ln) if ln.strip() else "" for ln in block.splitlines()]
    lines = original.splitlines()
    return "\n".join(lines[: start - 1] + new_lines + lines[end:]) + "\n"


def changed_lines(old: str, new: str) -> set[int]:
    """1-based lines of `new` that are inserted or replaced relative to `old` (blank lines ignored)."""
    # Compare stripped lines: re-indenting a block (e.g. wrapping it in try) is not a change.
    a = [ln.strip() for ln in old.splitlines()]
    b = [ln.strip() for ln in new.splitlines()]
    out: set[int] = set()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            out.update(j + 1 for j in range(j1, j2) if b[j])
    return out


def _runs(lines: set[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for ln in sorted(lines):
        if out and ln == out[-1][1] + 1:
            out[-1] = (out[-1][0], ln)
        else:
            out.append((ln, ln))
    return out


def _hits(
    node: ast.AST, changed: set[int], start: int | None = None, end: int | None = None
) -> bool:
    s = start if start is not None else getattr(node, "lineno", 0)
    e = end if end is not None else (getattr(node, "end_lineno", None) or s)
    return any(s <= ln <= e for ln in changed)


def _comment_lines(code: str) -> set[int]:
    return {ln for ln, _text, _full in _comments(code)}


def _docstring_ranges(tree: ast.Module) -> list[tuple[int, int]]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                out.append((body[0].lineno, body[0].end_lineno or body[0].lineno))
    return out


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name:
            return node
    return None


def _defined_names(tree: ast.AST) -> set[str]:
    return {
        n.name
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }


@dataclass
class View:
    code: str
    tree: ast.Module
    changed: set[int]
    original_tree: ast.Module
    target: str
    ruff_dead: list[Span]


Extractor = Callable[[View], list[tuple[int, int]]]


def _restating(v: View) -> list[tuple[int, int]]:
    lines = {ln for ln in _comment_lines(v.code) if ln in v.changed}
    for s, e in _docstring_ranges(v.tree):
        if any(s <= ln <= e for ln in v.changed):
            lines.update(range(s, e + 1))
    return _runs(lines)


def _log_noise(v: View) -> list[tuple[int, int]]:
    return [
        (n.lineno, n.end_lineno or n.lineno)
        for n in ast.walk(v.tree)
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and _is_log_call(n.value)
        and _hits(n, v.changed)
    ]


def _silent_fallback(v: View) -> list[tuple[int, int]]:
    out = []
    for n in ast.walk(v.tree):
        if isinstance(n, ast.ExceptHandler) and _hits(n, v.changed) and not reraises_or_exits(n):
            out.append((n.lineno, n.end_lineno or n.lineno))
        elif isinstance(n, ast.With | ast.AsyncWith) and n.lineno in v.changed:
            if any(call_name(i.context_expr) == "suppress" for i in n.items):
                out.append((n.lineno, n.lineno))
        elif (
            isinstance(n, ast.Expr | ast.Assign | ast.AnnAssign | ast.AugAssign | ast.Return)
            and n.lineno in v.changed
            and any(
                isinstance(c, ast.Call)
                and (
                    (call_name(c) == "get" and len(c.args) == 2)
                    or (call_name(c) == "getattr" and len(c.args) == 3)
                )
                for c in ast.walk(n)
            )
        ):
            out.append((n.lineno, n.end_lineno or n.lineno))
    return out


def _defensive(v: View) -> list[tuple[int, int]]:
    out = []
    for n in ast.walk(v.tree):
        if isinstance(n, ast.If | ast.Assert):
            s, e = n.lineno, n.test.end_lineno or n.lineno
            if any(s <= ln <= e for ln in v.changed):
                out.append((s, e))
    return out


def _hollow(v: View) -> list[tuple[int, int]]:
    fn = _find_function(v.tree, v.target)
    if fn is None:
        return []
    has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(fn)) or any(
        isinstance(n, ast.Call) and (ASSERTISH.match(call_name(n)) or call_name(n) in RAISES)
        for n in ast.walk(fn)
    )
    if not has_assert:
        return [header(fn)]
    out = []
    for n in ast.walk(fn):
        if (isinstance(n, ast.Assert) and _hits(n, v.changed)) or (
            isinstance(n, ast.ExceptHandler) and _hits(n, v.changed) and not reraises_or_exits(n)
        ):
            out.append((n.lineno, n.end_lineno or n.lineno))
        elif isinstance(n, ast.Expr | ast.Assign | ast.With) and n.lineno in v.changed:
            names = {call_name(c) for c in ast.walk(n) if isinstance(c, ast.Call)}
            if names & {"patch", "Mock", "MagicMock", "object"} or any(
                ASSERTISH.match(x) for x in names
            ):
                out.append((n.lineno, n.end_lineno or n.lineno))
    return out


def _reinvented(v: View) -> list[tuple[int, int]]:
    out = []
    new_names = _defined_names(v.tree) - _defined_names(v.original_tree)
    for n in ast.walk(v.tree):
        if (
            isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            and n.name in new_names
            and n.lineno in v.changed
        ):
            out.append((n.lineno, n.end_lineno or n.lineno))
    for block_owner in ast.walk(v.tree):
        body = getattr(block_owner, "body", None)
        if not isinstance(body, list):
            continue
        for i, st in enumerate(body):
            if isinstance(st, ast.For | ast.While) and st.lineno in v.changed:
                start = st.lineno
                prev = body[i - 1] if i > 0 else None
                if isinstance(prev, ast.Assign | ast.AnnAssign) and prev.lineno in v.changed:
                    start = prev.lineno
                out.append((start, st.end_lineno or st.lineno))
    return out


def _verbose(v: View) -> list[tuple[int, int]]:
    comments = _comment_lines(v.code)
    lines = v.code.splitlines()
    code_changed = {ln for ln in v.changed if ln not in comments and lines[ln - 1].strip()}
    return _runs(code_changed)


def _needless(v: View) -> list[tuple[int, int]]:
    new_names = _defined_names(v.tree) - _defined_names(v.original_tree)
    new_classes = [
        n for n in ast.walk(v.tree) if isinstance(n, ast.ClassDef) and n.name in new_names
    ]
    inside_new = {id(m) for c in new_classes for m in ast.walk(c) if m is not c}
    return [
        header(n)
        for n in ast.walk(v.tree)
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and n.name in new_names
        and n.lineno in v.changed
        and id(n) not in inside_new
    ]


def _dead(v: View) -> list[tuple[int, int]]:
    c = Ctx(v.tree, v.code.splitlines())
    spans = [(s.start, s.end) for s in v.ruff_dead]
    spans += list(unreachable(c))
    return [(s, e) for s, e in spans if any(s <= ln <= e for ln in v.changed)]


def _placeholder(v: View) -> list[tuple[int, int]]:
    c = Ctx(v.tree, v.code.splitlines())
    out = [(s, e) for s, e in stub_body(c) if any(s <= ln <= e for ln in v.changed)]
    for ln, text, _full in _comments(v.code):
        if ln in v.changed and (
            TODO.search(text) or PLACEHOLDER_PHRASE.search(text) or PLACEHOLDER_WORDS.search(text)
        ):
            out.append((ln, ln))
    return out


EXTRACTORS: dict[str, Extractor] = {
    "restating-comment": _restating,
    "log-noise": _log_noise,
    "silent-fallback": _silent_fallback,
    "defensive-redundancy": _defensive,
    "hollow-test": _hollow,
    "reinvented-stdlib": _reinvented,
    "verbose-logic": _verbose,
    "needless-abstraction": _needless,
    "dead-code": _dead,
    "placeholder": _placeholder,
}


def parse_pair(original: str, new: str | None) -> tuple[ast.Module, ast.Module]:
    if new is None:
        raise Reject("unformattable")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(new), ast.parse(original)
    except SyntaxError as e:
        raise Reject("syntax") from e


def extract(
    label: str,
    code: str,
    tree: ast.Module,
    original_tree: ast.Module,
    changed: set[int],
    target_name: str,
    region_lines: int,
    ruff_dead: list[Span],
) -> Injection:
    """Validate one injected region (its changed lines) and return its spans for `label`."""
    if _find_function(tree, target_name) is None:
        raise Reject("lost_function")
    if not changed:
        raise Reject("no_change")
    if len(changed) > max(40, 3 * region_lines):
        raise Reject("too_big")
    view = View(code, tree, changed, original_tree, target_name, ruff_dead)
    merged: list[tuple[int, int]] = []
    for s, e in sorted(set(EXTRACTORS[label](view))):
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    if not merged:
        raise Reject("no_pattern")
    labeled = {ln for s, e in merged for ln in range(s, e + 1)}
    unlabeled = len(changed - labeled)
    if unlabeled / len(changed) > MAX_UNLABELED.get(label, DEFAULT_MAX_UNLABELED):
        raise Reject("unrelated_changes")
    spans = [Span(s, e, label, source="inject") for s, e in merged]
    return Injection(code, spans, len(changed), unlabeled)


def finish(
    label: str,
    original: str,
    new: str | None,
    target_name: str,
    region_lines: int,
    ruff_dead: list[Span],
) -> Injection:
    """Validate a canonical single-region rewrite of `original` and return its spans."""
    tree, original_tree = parse_pair(original, new)
    assert new is not None
    changed = changed_lines(original, new)
    return extract(label, new, tree, original_tree, changed, target_name, region_lines, ruff_dead)


def new_line_of(original: str, new: str, old_line: int) -> int | None:
    """Line in `new` that holds unchanged `original` line `old_line`, if it survived unchanged."""
    a, b = original.splitlines(), new.splitlines()
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, _j2 in sm.get_opcodes():
        if tag == "equal" and i1 < old_line <= i2:
            return j1 + (old_line - i1)
    return None
