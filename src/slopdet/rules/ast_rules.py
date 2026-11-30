"""AST heuristics for baseline B0.

Each rule fires only on the most literal form of a pattern, so recall on judgment labels is
expected to be low. B0 answers "what can static analysis already find?", which the model has to
beat.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import re
import sys
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import pairwise

from slopdet.schema import Span


@dataclass
class Ctx:
    tree: ast.Module
    lines: list[str]
    parent: dict[ast.AST, ast.AST] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node

    def enclosing(self, node: ast.AST, kinds: tuple[type, ...]) -> ast.AST | None:
        cur = self.parent.get(node)
        while cur is not None and not isinstance(cur, kinds):
            cur = self.parent.get(cur)
        return cur


RuleFn = Callable[[Ctx], Iterator[tuple[int, int]]]
RULES: dict[str, tuple[str, RuleFn]] = {}


def rule(name: str, label: str) -> Callable[[RuleFn], RuleFn]:
    def deco(fn: RuleFn) -> RuleFn:
        RULES[name] = (label, fn)
        return fn

    return deco


# ------------------------------------------------------------------------------ helpers

Func = ast.FunctionDef | ast.AsyncFunctionDef
BROAD = {"Exception", "BaseException"}
EXIT_CALLS = {"exit", "_exit", "quit", "abort"}


def stmt_lists(tree: ast.AST) -> Iterator[list[ast.stmt]]:
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            block = getattr(node, name, None)
            if isinstance(block, list) and block and isinstance(block[0], ast.stmt):
                yield block


def header(node: Func | ast.ClassDef) -> tuple[int, int]:
    start = min([d.lineno for d in node.decorator_list] + [node.lineno])
    first = node.body[0].lineno
    return start, max(node.lineno, first - 1)


def body_without_docstring(node: Func | ast.ClassDef) -> list[ast.stmt]:
    body = node.body
    if body and is_docstring(body[0]):
        return body[1:]
    return body


def is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def call_name(node: ast.AST) -> str:
    """Final name of a call target: f(...) -> f, a.b.c(...) -> c."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def name_of(node: ast.AST | None) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def is_broad_handler(h: ast.ExceptHandler) -> bool:
    t = h.type
    if t is None:
        return True
    if isinstance(t, ast.Tuple):
        return any(name_of(e) in BROAD for e in t.elts)
    return name_of(t) in BROAD


def reraises_or_exits(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Raise):
            return True
        if isinstance(n, ast.Call) and call_name(n) in EXIT_CALLS:
            return True
    return False


def is_none(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def is_len_of(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and name_of(node.func) == "len"
        and len(node.args) == 1
        and name_of(node.args[0]) == name
    )


def int_const(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


# --------------------------------------------------------------------------- silent-fallback


@rule("broad_except_swallow", "silent-fallback")
def broad_except_swallow(c: Ctx) -> Iterator[tuple[int, int]]:
    for h in ast.walk(c.tree):
        if isinstance(h, ast.ExceptHandler) and is_broad_handler(h) and not reraises_or_exits(h):
            yield h.lineno, h.end_lineno or h.lineno
    for w in ast.walk(c.tree):
        if isinstance(w, ast.With | ast.AsyncWith):
            for item in w.items:
                e = item.context_expr
                if (
                    isinstance(e, ast.Call)
                    and call_name(e) == "suppress"
                    and any(name_of(a) in BROAD for a in e.args)
                ):
                    yield w.lineno, w.lineno


# ---------------------------------------------------------------------- defensive-redundancy

_BUILTIN_CTORS = {
    "list",
    "dict",
    "set",
    "tuple",
    "str",
    "int",
    "float",
    "bool",
    "frozenset",
    "bytes",
}


def _never_none(v: ast.AST) -> bool:
    if isinstance(v, ast.Constant):
        return v.value is not None
    if isinstance(
        v,
        ast.List
        | ast.Dict
        | ast.Set
        | ast.Tuple
        | ast.ListComp
        | ast.DictComp
        | ast.SetComp
        | ast.JoinedStr,
    ):
        return True
    if isinstance(v, ast.Call):
        f = name_of(v.func)
        return bool(f) and (f in _BUILTIN_CTORS or f[:1].isupper())  # type: ignore[index]
    return False


def _redundant_test(test: ast.AST, name: str, value: ast.AST) -> bool:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return _redundant_test(test.values[0], name, value)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test = test.operand
    if (
        isinstance(test, ast.Compare)
        and name_of(test.left) == name
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Is | ast.IsNot)
        and is_none(test.comparators[0])
    ):
        return True
    ctor = name_of(value.func) if isinstance(value, ast.Call) else None
    if name_of(test) == name:
        # Truthiness is only certain for instances of user classes, not containers or numbers.
        return bool(ctor) and ctor[:1].isupper()  # type: ignore[index]
    return (
        isinstance(test, ast.Call)
        and name_of(test.func) == "isinstance"
        and len(test.args) == 2
        and name_of(test.args[0]) == name
        and ctor is not None
        and name_of(test.args[1]) == ctor
    )


@rule("check_after_assign", "defensive-redundancy")
def check_after_assign(c: Ctx) -> Iterator[tuple[int, int]]:
    for block in stmt_lists(c.tree):
        for a, b in pairwise(block):
            if not (
                isinstance(a, ast.Assign)
                and len(a.targets) == 1
                and isinstance(a.targets[0], ast.Name)
                and _never_none(a.value)
                and isinstance(b, ast.If | ast.Assert)
            ):
                continue
            if _redundant_test(b.test, a.targets[0].id, a.value):
                yield b.lineno, b.test.end_lineno or b.lineno


def _guard_name(test: ast.AST) -> str | None:
    # Only len()-based guards: `if xs:` usually also guards against None, so it is not redundant.
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if isinstance(left, ast.Call) and name_of(left.func) == "len" and len(left.args) == 1:
            target = name_of(left.args[0])
            n = int_const(right)
            if target and (
                (isinstance(op, ast.Gt | ast.NotEq) and n == 0)
                or (isinstance(op, ast.GtE) and n == 1)
            ):
                return target
    return None


@rule("guard_before_loop", "defensive-redundancy")
def guard_before_loop(c: Ctx) -> Iterator[tuple[int, int]]:
    for node in ast.walk(c.tree):
        if (
            isinstance(node, ast.If)
            and not node.orelse
            and len(node.body) == 1
            and isinstance(node.body[0], ast.For)
            and not node.body[0].orelse
        ):
            g = _guard_name(node.test)
            if g is not None and name_of(node.body[0].iter) == g:
                yield node.lineno, node.test.end_lineno or node.lineno


_SIMPLE_TYPES = {"str", "int", "float", "bool", "dict", "list", "bytes", "tuple", "set"}


@rule("isinstance_of_annotated_param", "defensive-redundancy")
def isinstance_of_annotated_param(c: Ctx) -> Iterator[tuple[int, int]]:
    for fn in ast.walk(c.tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        ann = {
            a.arg: a.annotation.id
            for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
            if isinstance(a.annotation, ast.Name) and a.annotation.id in _SIMPLE_TYPES
        }
        if not ann:
            continue
        for stmt in body_without_docstring(fn):
            if not isinstance(stmt, ast.If | ast.Assert):
                continue
            t = stmt.test
            if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
                t = t.operand
            if (
                isinstance(t, ast.Call)
                and name_of(t.func) == "isinstance"
                and len(t.args) == 2
                and (p := name_of(t.args[0])) in ann
                and name_of(t.args[1]) == ann[p]
            ):
                yield stmt.lineno, stmt.test.end_lineno or stmt.lineno


@rule("hasattr_own_attribute", "defensive-redundancy")
def hasattr_own_attribute(c: Ctx) -> Iterator[tuple[int, int]]:
    for cls in ast.walk(c.tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        init = next(
            (s for s in cls.body if isinstance(s, ast.FunctionDef) and s.name == "__init__"), None
        )
        if init is None:
            continue
        attrs = {
            t.attr
            for n in ast.walk(init)
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Attribute) and name_of(t.value) == "self"
        }
        for meth in cls.body:
            if not isinstance(meth, ast.FunctionDef) or meth is init:
                continue
            for n in ast.walk(meth):
                if (
                    isinstance(n, ast.Call)
                    and name_of(n.func) == "hasattr"
                    and len(n.args) == 2
                    and name_of(n.args[0]) == "self"
                    and isinstance(n.args[1], ast.Constant)
                    and n.args[1].value in attrs
                ):
                    yield n.lineno, n.end_lineno or n.lineno


# ----------------------------------------------------------------------------- verbose-logic


@rule("range_len_index", "verbose-logic")
def range_len_index(c: Ctx) -> Iterator[tuple[int, int]]:
    for node in ast.walk(c.tree):
        if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)):
            continue
        it = node.iter
        if not (
            isinstance(it, ast.Call)
            and name_of(it.func) == "range"
            and len(it.args) == 1
            and isinstance(it.args[0], ast.Call)
            and name_of(it.args[0].func) == "len"
            and len(it.args[0].args) == 1
            and (seq := name_of(it.args[0].args[0]))
        ):
            continue
        i = node.target.id
        uses = [
            n for stmt in node.body for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id == i
        ]
        if uses and all(
            isinstance(n.ctx, ast.Load)
            and isinstance(p := c.parent.get(n), ast.Subscript)
            and p.slice is n
            and name_of(p.value) == seq
            and isinstance(p.ctx, ast.Load)
            for n in uses
        ):
            yield node.lineno, node.lineno


@rule("bool_assign_branches", "verbose-logic")
def bool_assign_branches(c: Ctx) -> Iterator[tuple[int, int]]:
    def bool_assign(block: list[ast.stmt]) -> tuple[str, bool] | None:
        if (
            len(block) == 1
            and isinstance(block[0], ast.Assign)
            and len(block[0].targets) == 1
            and isinstance(block[0].targets[0], ast.Name)
            and isinstance(block[0].value, ast.Constant)
            and isinstance(block[0].value.value, bool)
        ):
            return block[0].targets[0].id, block[0].value.value
        return None

    for node in ast.walk(c.tree):
        if isinstance(node, ast.If) and node.orelse:
            a, b = bool_assign(node.body), bool_assign(node.orelse)
            if a and b and a[0] == b[0] and a[1] != b[1]:
                yield node.lineno, node.end_lineno or node.lineno


# ------------------------------------------------------------------------- reinvented-stdlib


def _is_extreme_init(v: ast.AST) -> bool:
    if isinstance(v, ast.Subscript) and int_const(v.slice) == 0:
        return True
    if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.USub):
        v = v.operand
    return (
        isinstance(v, ast.Call)
        and name_of(v.func) == "float"
        and len(v.args) == 1
        and isinstance(v.args[0], ast.Constant)
        and str(v.args[0].value).lstrip("+-").lower() in {"inf", "infinity"}
    ) or is_none(v)


@rule("manual_max_min", "reinvented-stdlib")
def manual_max_min(c: Ctx) -> Iterator[tuple[int, int]]:
    for block in stmt_lists(c.tree):
        for a, b in pairwise(block):
            if not (
                isinstance(a, ast.Assign)
                and len(a.targets) == 1
                and (m := name_of(a.targets[0]))
                and _is_extreme_init(a.value)
                and isinstance(b, ast.For)
                and (v := name_of(b.target))
                and len(b.body) == 1
                and isinstance(b.body[0], ast.If)
                and not b.body[0].orelse
            ):
                continue
            inner = b.body[0]
            t = inner.test
            if isinstance(t, ast.BoolOp):  # "m is None or v > m"
                t = t.values[-1]
            ok_cmp = (
                isinstance(t, ast.Compare)
                and len(t.ops) == 1
                and isinstance(t.ops[0], ast.Gt | ast.Lt | ast.GtE | ast.LtE)
                and {name_of(t.left), name_of(t.comparators[0])} == {m, v}
            )
            ok_body = (
                len(inner.body) == 1
                and isinstance(inner.body[0], ast.Assign)
                and name_of(inner.body[0].targets[0]) == m
                and name_of(inner.body[0].value) == v
            )
            if ok_cmp and ok_body:
                yield a.lineno, b.end_lineno or b.lineno


def _accumulate(a: ast.stmt, b: ast.stmt, init_ok: Callable[[ast.AST], bool]) -> bool:
    if not (
        isinstance(a, ast.Assign)
        and len(a.targets) == 1
        and (acc := name_of(a.targets[0]))
        and init_ok(a.value)
        and isinstance(b, ast.For)
        and (v := name_of(b.target))
        and not b.orelse
        and len(b.body) == 1
        and isinstance(b.body[0], ast.AugAssign)
        and isinstance(b.body[0].op, ast.Add)
        and name_of(b.body[0].target) == acc
    ):
        return False
    val = b.body[0].value
    names = {n.id for n in ast.walk(val) if isinstance(n, ast.Name)}
    return v in names and acc not in names


@rule("manual_sum", "reinvented-stdlib")
def manual_sum(c: Ctx) -> Iterator[tuple[int, int]]:
    def zero(v: ast.AST) -> bool:
        return isinstance(v, ast.Constant) and type(v.value) in (int, float) and v.value == 0

    for block in stmt_lists(c.tree):
        for a, b in pairwise(block):
            if _accumulate(a, b, zero):
                yield a.lineno, b.end_lineno or b.lineno


@rule("manual_join", "reinvented-stdlib")
def manual_join(c: Ctx) -> Iterator[tuple[int, int]]:
    def empty_str(v: ast.AST) -> bool:
        return isinstance(v, ast.Constant) and v.value == ""

    for block in stmt_lists(c.tree):
        for a, b in pairwise(block):
            if _accumulate(a, b, empty_str):
                yield a.lineno, b.end_lineno or b.lineno


@rule("manual_reverse_range", "reinvented-stdlib")
def manual_reverse_range(c: Ctx) -> Iterator[tuple[int, int]]:
    for node in ast.walk(c.tree):
        if not (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and name_of(node.iter.func) == "range"
        ):
            continue
        args = node.iter.args
        if (
            len(args) == 3
            and isinstance(args[0], ast.BinOp)
            and isinstance(args[0].op, ast.Sub)
            and isinstance(args[0].left, ast.Call)
            and name_of(args[0].left.func) == "len"
            and int_const(args[0].right) == 1
            and isinstance(args[1], ast.UnaryOp)
            and int_const(args[1].operand) == 1
            and isinstance(args[2], ast.UnaryOp)
            and int_const(args[2].operand) == 1
        ):
            yield node.lineno, node.lineno


# --------------------------------------------------------------------------------- log-noise

EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿⭐✅❌✔✖]")
BANNER = re.compile(r"^\s*([=\-*#~_+])\1{4,}")
NARRATE = re.compile(
    r"^\s*(starting|start|successfully|success|done|finished|complete|completed|initializing|"
    r"initialising|loading|processing|step \d+)\b.*(\.\.\.|!)\s*$",
    re.IGNORECASE,
)
LOGGER_NAMES = re.compile(r"^_?(log|logger|logging|LOG|LOGGER)$")
LOG_LEVELS = {"debug", "info", "warning", "warn"}


def _literal_text(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else "{}"
            for v in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        s, n = node.left, node.right
        if (
            isinstance(n, ast.Constant)
            and isinstance(s, ast.Constant)
            and isinstance(s.value, str)
            and isinstance(n.value, int)
            and len(s.value) <= 3
        ):
            return s.value * n.value
    return None


def _is_log_call(call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Name):
        return f.id == "print"
    if isinstance(f, ast.Attribute) and f.attr in LOG_LEVELS:
        base = f.value
        base_name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")
        return bool(LOGGER_NAMES.match(base_name)) or base_name.endswith("logger")
    return False


@rule("noisy_log", "log-noise")
def noisy_log(c: Ctx) -> Iterator[tuple[int, int]]:
    for node in ast.walk(c.tree):
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and _is_log_call(node.value)
            and node.value.args
        ):
            continue
        text = _literal_text(node.value.args[0])
        if text and (EMOJI.search(text) or BANNER.match(text) or NARRATE.match(text)):
            yield node.lineno, node.end_lineno or node.lineno


# ------------------------------------------------------------------------------- hollow-test

ASSERTISH = re.compile(r"^(assert\w*|fail\w*|check\w*|verify\w*|expect\w*|validate\w*)$")
RAISES = {"raises", "warns", "deprecated_call", "assertRaises", "assertWarns"}


def _test_funcs(c: Ctx) -> Iterator[Func]:
    for node in ast.walk(c.tree):
        if not (
            isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name.startswith("test")
        ):
            continue
        if any(a.arg == "benchmark" for a in node.args.args):
            continue
        owner = c.parent.get(node)
        if isinstance(owner, ast.Module) or (
            isinstance(owner, ast.ClassDef)
            and (
                owner.name.startswith("Test")
                or any(call_name(b).endswith("TestCase") for b in owner.bases)
            )
        ):
            yield node


def _assertion_calls(fn: Func, helpers: frozenset[str] = frozenset()) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Call)
        and (ASSERTISH.match(call_name(n)) or call_name(n) in RAISES or call_name(n) in helpers)
    ]


def _assert_helpers(c: Ctx) -> frozenset[str]:
    """Non-test functions in the file that assert; tests that call them are not hollow."""
    names = set()
    for fn in ast.walk(c.tree):
        if (
            isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef)
            and not fn.name.startswith("test")
            and (any(isinstance(n, ast.Assert) for n in ast.walk(fn)) or _assertion_calls(fn))
        ):
            names.add(fn.name)
    return frozenset(names)


@rule("test_without_assertion", "hollow-test")
def test_without_assertion(c: Ctx) -> Iterator[tuple[int, int]]:
    helpers = _assert_helpers(c)
    for fn in _test_funcs(c):
        has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(fn))
        if not has_assert and not _assertion_calls(fn, helpers):
            yield header(fn)


def _existence_only(test: ast.AST) -> bool:
    if isinstance(test, ast.Name | ast.Attribute):
        return True
    if isinstance(test, ast.Call) and name_of(test.func) == "isinstance":
        return True
    return (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and is_none(test.comparators[0])
    )


@rule("trivial_assert", "hollow-test")
def trivial_assert(c: Ctx) -> Iterator[tuple[int, int]]:
    for fn in _test_funcs(c):
        asserts = [n for n in ast.walk(fn) if isinstance(n, ast.Assert)]
        for a in asserts:
            if isinstance(a.test, ast.Constant) and bool(a.test.value):
                yield a.lineno, a.end_lineno or a.lineno
        for call in _assertion_calls(fn):
            if (
                call_name(call) == "assertTrue"
                and call.args
                and isinstance(call.args[0], ast.Constant)
                and call.args[0].value is True
            ):
                yield call.lineno, call.end_lineno or call.lineno
        if asserts and not _assertion_calls(fn) and all(_existence_only(a.test) for a in asserts):
            for a in asserts:
                yield a.lineno, a.end_lineno or a.lineno


@rule("test_swallows_failure", "hollow-test")
def test_swallows_failure(c: Ctx) -> Iterator[tuple[int, int]]:
    for fn in _test_funcs(c):
        for h in ast.walk(fn):
            if not isinstance(h, ast.ExceptHandler):
                continue
            catches_assert = name_of(h.type) == "AssertionError"
            if (
                (is_broad_handler(h) or catches_assert)
                and not reraises_or_exits(h)
                and not any(
                    ASSERTISH.match(call_name(n)) for n in ast.walk(h) if isinstance(n, ast.Call)
                )
            ):
                yield h.lineno, h.end_lineno or h.lineno


# ---------------------------------------------------------------------- needless-abstraction


def _params(fn: Func) -> tuple[list[str], list[str], str | None, str | None]:
    pos = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if pos and pos[0] in {"self", "cls"}:
        pos = pos[1:]
    kw = [a.arg for a in fn.args.kwonlyargs]
    va = fn.args.vararg.arg if fn.args.vararg else None
    kwa = fn.args.kwarg.arg if fn.args.kwarg else None
    return pos, kw, va, kwa


@rule("pass_through_wrapper", "needless-abstraction")
def pass_through_wrapper(c: Ctx) -> Iterator[tuple[int, int]]:
    for fn in ast.walk(c.tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        if fn.decorator_list or (fn.name.startswith("__") and fn.name.endswith("__")):
            continue
        body = body_without_docstring(fn)
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            continue
        call = body[0].value
        if isinstance(call, ast.Await):
            call = call.value
        if not isinstance(call, ast.Call):
            continue
        if isinstance(c.parent.get(fn), ast.ClassDef):
            # Methods often implement an interface; only flag a pure super() delegation.
            f = call.func
            if not (
                isinstance(f, ast.Attribute)
                and f.attr == fn.name
                and isinstance(f.value, ast.Call)
                and name_of(f.value.func) == "super"
            ):
                continue
        pos, kw, va, kwa = _params(fn)
        if not pos and not kw and not va and not kwa:
            continue
        # Each parameter is forwarded unchanged: a prefix positionally, the rest as name=name.
        positional = [name_of(a) for a in call.args if not isinstance(a, ast.Starred)]
        args_ok = positional == pos[: len(positional)]
        star_ok = [name_of(a.value) for a in call.args if isinstance(a, ast.Starred)] == (
            [va] if va else []
        )
        kws = {k.arg: name_of(k.value) for k in call.keywords if k.arg is not None}
        kw_ok = kws == {k: k for k in pos[len(positional) :] + kw}
        dstar = [name_of(k.value) for k in call.keywords if k.arg is None]
        dstar_ok = dstar == ([kwa] if kwa else [])
        if args_ok and star_ok and kw_ok and dstar_ok:
            yield header(fn)


@rule("single_method_class", "needless-abstraction")
def single_method_class(c: Ctx) -> Iterator[tuple[int, int]]:
    for cls in ast.walk(c.tree):
        if not isinstance(cls, ast.ClassDef) or cls.decorator_list or cls.keywords:
            continue
        if any(name_of(b) != "object" for b in cls.bases):
            continue
        body = body_without_docstring(cls)
        if len(body) != 2:
            continue
        init, meth = body
        if not isinstance(init, ast.FunctionDef) or not isinstance(meth, ast.FunctionDef):
            continue
        if init.name != "__init__" or meth.name.startswith("__") or meth.decorator_list:
            continue
        only_stores = all(
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Attribute)
            and name_of(s.targets[0].value) == "self"
            for s in body_without_docstring(init)
        )
        if only_stores:
            yield header(cls)


# ------------------------------------------------------------------------------- placeholder

ABSTRACT_DECOS = {"abstractmethod", "abstractproperty", "overload", "abstractclassmethod"}


def _abstract_context(fn: Func, c: Ctx) -> bool:
    if any(call_name(d) in ABSTRACT_DECOS for d in fn.decorator_list):
        return True
    cls = c.parent.get(fn)
    if not isinstance(cls, ast.ClassDef):
        return False
    bases = {call_name(b) for b in cls.bases} | {call_name(k.value) for k in cls.keywords}
    if bases & {"ABC", "ABCMeta", "Protocol", "Interface"}:
        return True
    return cls.name.startswith(("Base", "Abstract")) or cls.name.endswith(
        ("Mixin", "Interface", "Protocol", "Base")
    )


@rule("stub_body", "placeholder")
def stub_body(c: Ctx) -> Iterator[tuple[int, int]]:
    for fn in ast.walk(c.tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) or _abstract_context(fn, c):
            continue
        body = body_without_docstring(fn)
        if len(body) != 1:
            continue
        s = body[0]
        is_stub = isinstance(s, ast.Pass) or (
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Constant)
            and s.value.value is Ellipsis
        )
        module_level = isinstance(c.parent.get(fn), ast.Module)
        raises_nie = (
            isinstance(s, ast.Raise)
            and s.exc is not None
            and call_name(s.exc) == "NotImplementedError"
        )
        if is_stub or (raises_nie and module_level):
            yield s.lineno, s.end_lineno or s.lineno


# --------------------------------------------------------------------------------- dead-code


@rule("unreachable", "dead-code")
def unreachable(c: Ctx) -> Iterator[tuple[int, int]]:
    for block in stmt_lists(c.tree):
        for i, s in enumerate(block[:-1]):
            if isinstance(s, ast.Return | ast.Raise | ast.Continue | ast.Break):
                yield block[i + 1].lineno, block[-1].end_lineno or block[-1].lineno
                break


# ----------------------------------------------------------------------- hallucinated-import

_UNSAFE_STDLIB = {
    "antigravity",
    "this",
    "idlelib",
    "turtle",
    "turtledemo",
    "tkinter",
    "__hello__",
    "__phello__",
    "ensurepip",
    "pydoc_data",
    "venv",
}
# Names that existed in older Pythons; code written then is not hallucinating.
_REMOVED = {
    "collections": {
        "Mapping",
        "MutableMapping",
        "Sequence",
        "MutableSequence",
        "Iterable",
        "Iterator",
        "Callable",
        "Set",
        "MutableSet",
        "Hashable",
        "Sized",
        "Container",
        "Generator",
        "KeysView",
        "ItemsView",
        "ValuesView",
        "MappingView",
        "Awaitable",
        "Coroutine",
        "AsyncIterable",
        "AsyncIterator",
    },
    "inspect": {"getargspec", "formatargspec", "getmoduleinfo"},
    "cgi": {"escape", "parse_qs", "parse_qsl"},
    "time": {"clock"},
    "base64": {"encodestring", "decodestring"},
    "fractions": {"gcd"},
    "asyncio": {"async", "coroutine"},
    "typing": {"io", "re"},
    "unittest": {"makeSuite", "findTestCases", "getTestCaseNames"},
    "configparser": {"SafeConfigParser"},
    "string": {"maketrans", "letters", "lowercase", "uppercase"},
    "xml.etree.cElementTree": set(),
    # Python 2 names that parse fine under Python 3 grammar.
    "sys": {"maxint", "setdefaultencoding", "exc_clear", "getrefcount"},
    "os": {"getcwdu", "errno"},
    "itertools": {"izip", "imap", "ifilter", "izip_longest", "ifilterfalse"},
    "urllib": {
        "urlencode",
        "urlopen",
        "quote",
        "unquote",
        "quote_plus",
        "unquote_plus",
        "urlretrieve",
        "FancyURLopener",
        "URLopener",
        "pathname2url",
        "url2pathname",
        "splittype",
        "splithost",
    },
    "email": {
        "MIMEText",
        "MIMEMultipart",
        "MIMEBase",
        "MIMEImage",
        "MIMEAudio",
        "Utils",
        "Encoders",
        "Header",
    },
    "types": {
        "StringType",
        "UnicodeType",
        "ListType",
        "DictType",
        "IntType",
        "StringTypes",
        "ClassType",
        "NoneType",
    },
    # Windows-only names in cross-platform modules.
    "ctypes": {
        "WinError",
        "WINFUNCTYPE",
        "windll",
        "oledll",
        "WinDLL",
        "OleDLL",
        "HRESULT",
        "FormatError",
        "GetLastError",
        "get_last_error",
        "set_last_error",
    },
    "signal": {"CTRL_C_EVENT", "CTRL_BREAK_EVENT", "SIGBREAK"},
}
# Python 2 modules that are packages in Python 3 (email.MIMEText) and Windows-only modules.
_PLATFORM_OR_PY2 = {
    "msvcrt",
    "winreg",
    "winsound",
    "_winapi",
    "nt",
    "_winreg",
    "email.MIMEText",
    "email.MIMEMultipart",
    "email.MIMEBase",
    "email.Utils",
    "email.Encoders",
    "email.Header",
}


@functools.cache
def _stdlib_exports(module: str) -> frozenset[str] | None:
    try:
        return frozenset(dir(importlib.import_module(module)))
    except Exception:
        return None


@functools.cache
def _spec_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _in_import_guard(node: ast.AST, c: Ctx) -> bool:
    try_node = c.enclosing(node, (ast.Try,))
    if not isinstance(try_node, ast.Try):
        return False
    return any(
        h.type is None
        or call_name(h.type) in {"ImportError", "ModuleNotFoundError", "Exception"}
        or (
            isinstance(h.type, ast.Tuple)
            and any(call_name(e) in {"ImportError", "ModuleNotFoundError"} for e in h.type.elts)
        )
        for h in try_node.handlers
    )


def _stdlib_top(module: str) -> bool:
    top = module.split(".")[0]
    return (
        top in sys.stdlib_module_names
        and top not in _UNSAFE_STDLIB
        and module not in _PLATFORM_OR_PY2
        and top not in _PLATFORM_OR_PY2
    )


@rule("missing_stdlib_name", "hallucinated-import")
def missing_stdlib_name(c: Ctx) -> Iterator[tuple[int, int]]:
    for node in ast.walk(c.tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (
                    _stdlib_top(alias.name)
                    and not _in_import_guard(node, c)
                    and not _spec_exists(alias.name)
                ):
                    yield node.lineno, node.end_lineno or node.lineno
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod = node.module
            if (
                not _stdlib_top(mod)
                or _in_import_guard(node, c)
                or (mod in _REMOVED and not _REMOVED[mod])
            ):
                continue
            exports = _stdlib_exports(mod)
            if exports is None:
                if not _spec_exists(mod):
                    yield node.lineno, node.end_lineno or node.lineno
                continue
            removed = _REMOVED.get(mod, set())
            for alias in node.names:
                n = alias.name
                if n == "*" or n in exports or n in removed:
                    continue
                if not _spec_exists(f"{mod}.{n}"):
                    yield node.lineno, node.end_lineno or node.lineno
                    break


# ------------------------------------------------------------------------------------ runner


def ast_spans(code: str) -> list[Span]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return []
    c = Ctx(tree, code.splitlines())
    out: list[Span] = []
    for name, (label, fn) in RULES.items():
        for start, end in fn(c):
            out.append(Span(start, max(start, end), label, source=f"ast:{name}"))
    return out
