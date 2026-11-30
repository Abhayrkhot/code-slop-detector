"""Comment and docstring heuristics for baseline B0: restating comments and placeholder text.

A comment "restates" its code when almost all of its content words already appear in the code
it sits on (identifiers split into words, plus a few words for common operators). Comments that
say why, warn, or reference something are never flagged.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import warnings
from collections.abc import Iterator

from slopdet.schema import Span

STOP = set(
    [
        "a",
        "an",
        "the",
        "to",
        "of",
        "and",
        "or",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "into",
        "onto",
        "is",
        "are",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "we",
        "our",
        "us",
        "you",
        "your",
        "i",
        "my",
        "me",
        "then",
        "than",
        "so",
        "as",
        "if",
        "else",
        "when",
        "while",
        "each",
        "every",
        "all",
        "any",
        "some",
        "new",
        "given",
        "current",
        "here",
        "there",
        "now",
        "just",
        "also",
        "do",
        "does",
        "done",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
        "shall",
        "should",
        "which",
        "what",
        "who",
        "whom",
        "whose",
        "how",
        "up",
        "down",
        "out",
        "over",
        "under",
        "via",
        "per",
        "using",
        "use",
        "used",
    ]
)
# Comments containing these explain intent or constraints rather than restating code.
WHY = re.compile(
    r"\b(because|since|why|note|so that|otherwise|workaround|hack|todo|fixme|xxx|ensure|avoid|"
    r"must|need|needs|needed|assum\w*|caution|warning|careful|https?|see|instead|unless|until|"
    r"in case|i\.e|e\.g|cf|bug|issue|order|faster|slow|expensive|safe|thread|race|legacy|compat\w*)\b",
    re.IGNORECASE,
)
# Words that a code construct "says" even though they are not identifiers.
OPERATOR_WORDS: list[tuple[re.Pattern[str], set[str]]] = [
    (re.compile(r"\+=\s*1\b"), {"increment", "increase", "add", "one"}),
    (re.compile(r"-=\s*1\b"), {"decrement", "decrease", "subtract", "one"}),
    (re.compile(r"\+="), {"add", "append", "accumulate", "increase"}),
    (re.compile(r"^\s*return\b"), {"return", "result"}),
    (re.compile(r"^\s*for\b"), {"loop", "iterate", "through", "over", "each", "every"}),
    (re.compile(r"^\s*while\b"), {"loop", "while", "until", "repeat"}),
    (re.compile(r"^\s*if\b"), {"check", "whether", "condition", "if"}),
    (re.compile(r"^\s*(import|from)\b"), {"import", "module", "library", "libraries", "modules"}),
    (re.compile(r"^\s*raise\b"), {"raise", "throw", "error", "exception"}),
    (re.compile(r"^\s*try\b|except\b"), {"try", "handle", "catch", "error", "exception"}),
    (re.compile(r"^\s*class\b"), {"class", "define", "create"}),
    (re.compile(r"^\s*(async\s+)?def\b"), {"define", "function", "method", "helper"}),
    (re.compile(r"^\s*with\b"), {"open", "context", "with"}),
    (re.compile(r"\bprint\("), {"print", "display", "show", "output"}),
    (re.compile(r"\blen\("), {"length", "number", "count", "size"}),
    (re.compile(r"\.append\("), {"add", "append", "push", "insert"}),
    (re.compile(r"=\s*\[\]"), {"list", "empty", "initialize", "create"}),
    (re.compile(r"=\s*\{\}"), {"dict", "dictionary", "empty", "initialize", "create", "map"}),
    (re.compile(r"\bNone\b"), {"none", "null", "nothing", "empty"}),
    (
        re.compile(r"(?<![=!<>])=(?!=)"),
        {"set", "assign", "store", "save", "initialize", "create", "variable", "value"},
    ),
    (re.compile(r"\bTrue\b|\bFalse\b"), {"true", "false", "flag"}),
    (re.compile(r"\bopen\("), {"open", "file", "read"}),
    (re.compile(r"\.sort\(|\bsorted\("), {"sort", "order"}),
]
TODO = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
REFERENCE = re.compile(
    r"(#\d+|https?://|\b[A-Z][A-Z0-9]+-\d+\b|\b(TODO|FIXME|XXX|HACK)\(\w[\w.@-]*\))"
)
PLACEHOLDER_PHRASE = re.compile(
    r"\b(in a real (implementation|application|system|scenario|world|app)|for now\b|"
    r"simplified (version|implementation|example)|placeholder (value|data|implementation|code|logic|function)|replace (this )?with (the )?"
    r"(actual|real|your)|your[_ ]api[_ ]key|dummy (data|value|implementation)|"
    r"mock (data|implementation)|implement (this|me)\b|not (yet )?implemented yet|"
    r"add (your|more) (logic|code) here)",
    re.IGNORECASE,
)
DOC_SECTION = re.compile(
    r"^\s*(args|arguments|parameters|params|returns?|yields?|raises|attributes)\s*:?\s*$", re.I
)
DOC_UNDERLINE = re.compile(r"^\s*-{3,}\s*$")
DOC_ENTRY = re.compile(r"^\s*\*{0,2}(\w+)\s*(\(([^)]*)\))?\s*:\s*(.*)$")
DOC_FILLER = {
    "function",
    "method",
    "returns",
    "return",
    "given",
    "specified",
    "provided",
    "object",
    "instance",
    "value",
    "values",
}


def split_words(text: str) -> list[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return [w.lower() for w in re.findall(r"[A-Za-z]+", text)]


def norm(word: str) -> str:
    for suf in ("ing", "ed", "es", "s", "er", "ly"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            word = word[: -len(suf)]
            break
    return word[:6]


def content_words(text: str) -> list[str]:
    return [w for w in split_words(text) if w not in STOP and len(w) > 1]


def code_vocab(code: str) -> set[str]:
    vocab = {norm(w) for w in split_words(code)}
    for pat, words in OPERATOR_WORDS:
        if pat.search(code):
            vocab |= {norm(w) for w in words}
    return vocab


def restates(comment: str, code: str, max_words: int = 8, coverage: float = 0.8) -> bool:
    if WHY.search(comment) or TODO.search(comment):
        return False
    words = content_words(comment)
    if not 1 <= len(words) <= max_words:
        return False
    vocab = code_vocab(code)
    hits = sum(norm(w) in vocab for w in words)
    return hits / len(words) >= coverage


def _looks_like_code(text: str) -> bool:
    t = text.strip()
    if not t or (" " not in t and not re.search(r"[=(.]", t)):
        return False
    try:
        ast.parse(t)
    except SyntaxError:
        return False
    return bool(re.search(r"[=()\[\]:.]", t))


def _comments(code: str) -> list[tuple[int, str, bool]]:
    """(line, text without '#', is_full_line) for every comment."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                full = tok.line[: tok.start[1]].strip() == ""
                out.append((tok.start[0], tok.string.lstrip("#").strip(), full))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    return out


def restating_comment_spans(code: str) -> Iterator[Span]:
    lines = code.splitlines()
    comments = _comments(code)
    by_line = {ln: (text, full) for ln, text, full in comments}
    i = 0
    while i < len(comments):
        ln, text, full = comments[i]
        if not full:
            code_part = lines[ln - 1].split("#", 1)[0]
            if code_part.strip() and restates(text, code_part) and not _looks_like_code(text):
                yield Span(ln, ln, "restating-comment", source="comment:trailing")
            i += 1
            continue
        # A block of consecutive full-line comments.
        start = ln
        texts = [text]
        while (
            i + 1 < len(comments)
            and comments[i + 1][0] == comments[i][0] + 1
            and comments[i + 1][2]
        ):
            i += 1
            texts.append(comments[i][1])
        end = comments[i][0]
        i += 1
        nxt = end  # 0-based index of the line after the block
        if (
            nxt >= len(lines)
            or not lines[nxt].strip()
            or (nxt + 1 in by_line and by_line[nxt + 1][1])
        ):
            continue
        block = " ".join(texts)
        if any(_looks_like_code(t) for t in texts):
            continue
        if len(content_words(block)) >= 2 and restates(block, lines[nxt]):
            yield Span(start, end, "restating-comment", source="comment:block")


def _doc_entry_restates(line: str) -> bool | None:
    m = DOC_ENTRY.match(line)
    if not m:
        return None
    name, typ, desc = m.group(1), m.group(3) or "", m.group(4)
    if not desc.strip():
        return True
    vocab = {norm(w) for w in split_words(f"{name} {typ}")} | {norm(w) for w in DOC_FILLER}
    words = content_words(desc)
    return (
        bool(words) and len(words) <= 8 and sum(norm(w) in vocab for w in words) / len(words) >= 0.8
    )


def restating_docstring_spans(code: str) -> Iterator[Span]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) or not fn.body:
            continue
        doc_node = fn.body[0]
        if not (
            isinstance(doc_node, ast.Expr)
            and isinstance(doc_node.value, ast.Constant)
            and isinstance(doc_node.value.value, str)
        ):
            continue
        doc = doc_node.value.value
        doc_lines = [ln.strip() for ln in doc.strip().splitlines()]
        if not doc_lines or WHY.search(doc) or PLACEHOLDER_PHRASE.search(doc):
            continue
        params = " ".join(a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs)
        anns = " ".join(
            ast.unparse(a.annotation)
            for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
            if a.annotation is not None
        )
        ret = ast.unparse(fn.returns) if fn.returns is not None else ""
        signature = f"def {fn.name}({params}) {anns} {ret} return"
        if not restates(doc_lines[0], signature + " " + " ".join(DOC_FILLER), max_words=10):
            continue
        rest_ok = True
        for ln in doc_lines[1:]:
            if not ln or DOC_SECTION.match(ln) or DOC_UNDERLINE.match(ln):
                continue
            if ln.lower().startswith("raises"):
                rest_ok = False
                break
            entry = _doc_entry_restates(ln)
            if entry is None:
                entry = restates(ln, signature, max_words=10)
            if not entry:
                rest_ok = False
                break
        if rest_ok:
            yield Span(
                doc_node.lineno,
                doc_node.end_lineno or doc_node.lineno,
                "restating-comment",
                source="docstring",
            )


def placeholder_text_spans(code: str) -> Iterator[Span]:
    for ln, text, _full in _comments(code):
        if (TODO.search(text) and not REFERENCE.search(text)) or PLACEHOLDER_PHRASE.search(text):
            yield Span(ln, ln, "placeholder", source="comment:placeholder")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and PLACEHOLDER_PHRASE.search(node.value)
        ):
            yield Span(
                node.lineno,
                node.end_lineno or node.lineno,
                "placeholder",
                source="string:placeholder",
            )


def comment_spans(code: str) -> list[Span]:
    return [
        *restating_comment_spans(code),
        *restating_docstring_spans(code),
        *placeholder_text_spans(code),
    ]
