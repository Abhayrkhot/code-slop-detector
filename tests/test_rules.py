import textwrap

import pytest

from slopdet.rules import merge_spans, run_rules
from slopdet.schema import Span


def labels_at(code: str) -> set[tuple[str, int]]:
    """(label, start line) for every merged span B0 finds."""
    return {(s.label, s.start) for s in run_rules(textwrap.dedent(code).lstrip("\n"))}


def has(code: str, label: str, line: int | None = None) -> bool:
    found = labels_at(code)
    return any(lab == label and (line is None or ln == line) for lab, ln in found)


# ------------------------------------------------------------------ positives (one per rule)

POSITIVE = [
    (
        "silent-fallback",
        4,
        """
        def load(raw):
            try:
                return json.loads(raw)
            except Exception:
                return {}
        """,
    ),
    (
        "defensive-redundancy",
        2,
        """
        client = HttpClient(url)
        if client is not None:
            client.get("/")
        """,
    ),
    (
        "defensive-redundancy",
        1,
        """
        if len(items) > 0:
            for item in items:
                handle(item)
        """,
    ),
    (
        "defensive-redundancy",
        2,
        """
        def f(name: str):
            if not isinstance(name, str):
                raise TypeError(name)
            return name
        """,
    ),
    (
        "verbose-logic",
        1,
        """
        for i in range(len(names)):
            print(names[i])
        """,
    ),
    (
        "verbose-logic",
        2,
        """
        def ok(x):
            if x > 3:
                return True
            else:
                return False
        """,
    ),
    (
        "reinvented-stdlib",
        2,
        """
        def biggest(items):
            largest = items[0]
            for x in items:
                if x > largest:
                    largest = x
            return largest
        """,
    ),
    (
        "reinvented-stdlib",
        2,
        """
        def total(xs):
            t = 0
            for x in xs:
                t += x
            return t
        """,
    ),
    (
        "log-noise",
        2,
        """
        def run():
            print("🚀 Starting data processing...")
        """,
    ),
    (
        "log-noise",
        2,
        """
        def run():
            logger.info("=" * 50)
        """,
    ),
    (
        "hollow-test",
        1,
        """
        def test_parse():
            parse("a,b")
        """,
    ),
    (
        "hollow-test",
        3,
        """
        def test_build():
            obj = build()
            assert obj is not None
        """,
    ),
    (
        "hollow-test",
        2,
        """
        def test_true():
            assert True
        """,
    ),
    (
        "needless-abstraction",
        1,
        """
        def load_config(path):
            return read_json(path)
        """,
    ),
    (
        "needless-abstraction",
        1,
        """
        class DataProcessor:
            def __init__(self, data):
                self.data = data

            def process(self):
                return [x * 2 for x in self.data]
        """,
    ),
    (
        "placeholder",
        2,
        """
        def save(record):
            pass
        """,
    ),
    (
        "placeholder",
        2,
        """
        def save(record):
            # TODO: handle retries
            db.write(record)
        """,
    ),
    (
        "placeholder",
        2,
        """
        def charge(card):
            # In a real implementation, call the payment API here
            return True
        """,
    ),
    (
        "dead-code",
        3,
        """
        def f():
            return 1
            print("never")
        """,
    ),
    ("dead-code", 1, "import os\n\nx = 1\n"),
    (
        "restating-comment",
        2,
        """
        def bump(counter):
            # Increment the counter by one
            counter += 1
            return counter
        """,
    ),
    (
        "restating-comment",
        2,
        '''
        def get_user(user_id: int) -> User:
            """Get the user by user id.

            Args:
                user_id (int): The user id.

            Returns:
                User: The user.
            """
            return db.users[user_id]
        ''',
    ),
    ("hallucinated-import", 1, "from os import fastwalk\n\nfastwalk('.')\n"),
    (
        "needless-abstraction",
        2,
        """
        class Child(Base):
            def save(self, record, force=False):
                return super().save(record, force=force)
        """,
    ),
]


@pytest.mark.parametrize(("label", "line", "code"), POSITIVE)
def test_positive(label, line, code):
    assert has(code, label, line), labels_at(code)


# --------------------------------------------------------------- near misses (must not fire)

NEGATIVE = [
    (
        "silent-fallback",
        """
        def load(path):
            try:
                return open(path).read()
            except FileNotFoundError:
                return DEFAULT
        """,
    ),
    (
        "silent-fallback",
        """
        def run(job):
            try:
                job()
            except Exception:
                log.exception("job failed")
                raise
        """,
    ),
    (
        "defensive-redundancy",
        """
        user = lookup(uid)
        if user is not None:
            greet(user)
        """,
    ),
    (
        "defensive-redundancy",
        """
        if items:
            for item in items:
                handle(item)
        else:
            warn()
        """,
    ),
    (
        "verbose-logic",
        """
        for i in range(len(names)):
            names[i] = names[i].strip()
        """,
    ),
    (
        "restating-comment",
        """
        def wait(client):
            # Retry once: the upstream API drops the first request after idle
            client.ping()
        """,
    ),
    (
        "restating-comment",
        '''
        def area(r):
            """Area of a circle in square metres; r is in metres."""
            return 3.14159 * r * r
        ''',
    ),
    (
        "placeholder",
        """
        from abc import ABC, abstractmethod

        class Store(ABC):
            @abstractmethod
            def save(self, record):
                pass
        """,
    ),
    (
        "placeholder",
        """
        def save(record):
            # TODO(#1234): batch writes
            db.write(record)
        """,
    ),
    (
        "hollow-test",
        """
        def test_parse():
            assert parse("a,b") == ["a", "b"]
        """,
    ),
    (
        "hollow-test",
        """
        def test_raises():
            with pytest.raises(ValueError):
                parse("")
        """,
    ),
    (
        "needless-abstraction",
        """
        def load_config(path):
            return read_json(path, strict=True)
        """,
    ),
    ("log-noise", 'def run():\n    logger.info("cache miss for key %s", key)\n'),
    (
        "hallucinated-import",
        "try:\n    from collections import Mapping\nexcept ImportError:\n    from collections.abc import Mapping\n",
    ),
    ("hallucinated-import", "from collections import Mapping\n"),
    ("hallucinated-import", "from os import path\nimport os.path\n"),
    # Regressions found by spot-checking B0 on the human test split.
    (
        "needless-abstraction",
        """
        class Field(serializers.Field):
            def to_representation(self, obj):
                return OrderedDict(obj)
        """,
    ),
    (
        "defensive-redundancy",
        """
        uris = self.get("redirect_uris")
        if uris:
            for uri in uris:
                validate(uri)
        """,
    ),
    ("placeholder", 'NAMES = ["John Doe", "Alice Placeholder"]\n'),
    (
        "restating-comment",
        """
        # network
        net_name = "_".join((args.algorithm, args.network))
        """,
    ),
    (
        "hollow-test",
        """
        class TestDiscovery:
            def _check(self, key, value):
                assert validate(key, value)

            def test_alg_values(self):
                self._check("alg", ["A128KW"])
        """,
    ),
    (
        "hollow-test",
        """
        def test_encode_speed(benchmark):
            benchmark(encode, DATA)
        """,
    ),
    ("hallucinated-import", "from sys import maxint\nimport msvcrt\n"),
    ("hallucinated-import", "from email.MIMEText import MIMEText\nfrom urllib import urlencode\n"),
]


@pytest.mark.parametrize(("label", "code"), NEGATIVE)
def test_negative(label, code):
    assert not has(code, label), labels_at(code)


def test_merge_spans_unions_same_label_only():
    spans = [
        Span(1, 3, "silent-fallback", source="ruff:S110"),
        Span(2, 4, "silent-fallback", source="ast:x"),
        Span(2, 2, "dead-code", source="ruff:F841"),
        Span(6, 6, "silent-fallback", source="ast:x"),
    ]
    merged = merge_spans(spans)
    assert [(s.start, s.end, s.label) for s in merged] == [
        (1, 4, "silent-fallback"),
        (2, 2, "dead-code"),
        (6, 6, "silent-fallback"),
    ]
    assert merged[0].source == "ast:x+ruff:S110"


def test_unparseable_code_returns_no_ast_spans():
    assert run_rules("def broken(:\n") == []


def test_merge_spans_keeps_highest_score():
    merged = merge_spans([Span(1, 2, "log-noise", score=0.5), Span(2, 3, "log-noise", score=0.9)])
    assert [(s.start, s.end, s.score) for s in merged] == [(1, 3, 0.9)]
