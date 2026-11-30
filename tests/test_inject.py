import gzip
import json
import textwrap
from dataclasses import asdict

import pytest

from slopdet.canon import format_source
from slopdet.corpus import split_for
from slopdet.inject.pipeline import build_injected, build_requests
from slopdet.inject.splice import Reject, extract_code, finish, splice
from slopdet.inject.targets import eligible_labels, find_targets
from slopdet.rules.ruff_rules import ruff_spans_many
from slopdet.schema import Sample, read_jsonl, write_jsonl

ORIGINAL = format_source(
    textwrap.dedent(
        """
        import json


        def load(path):
            with open(path) as f:
                data = json.load(f)
            return data["items"]


        class Store:
            def total(self, rows):
                values = [r.price for r in rows]
                values = [v for v in values if v]
                return sum(values)


        def test_total():
            s = Store()
            rows = []
            assert s.total(rows) == 0
        """
    ).lstrip()
)
assert ORIGINAL is not None


def tgt(name):
    return next(t for t in find_targets(ORIGINAL, "tests/test_store.py") if t.name == name)


def rewrite(name, new_func, label):
    t = tgt(name)
    new = format_source(splice(ORIGINAL, t.start, t.end, t.indent, new_func))
    dead = [s for s in ruff_spans_many([new])[0] if s.label == "dead-code"] if new else []
    return finish(label, ORIGINAL, new, t.name, t.lines(), dead)


def span_text(inj):
    lines = inj.code.splitlines()
    return [lines[s.start - 1 : s.end] for s in inj.spans]


def test_targets():
    names = {t.name: t for t in find_targets(ORIGINAL, "tests/test_store.py")}
    assert set(names) == {"load", "total", "test_total"}
    assert names["total"].kind == "method"
    assert names["total"].indent == "    "
    assert names["total"].calls == ("sum",)
    assert names["test_total"].kind == "test"
    assert names["test_total"].has_assertions
    assert "hollow-test" in eligible_labels(names["test_total"])
    assert "hollow-test" not in eligible_labels(names["load"])


def test_extract_code():
    assert extract_code("Here:\n```python\ndef f():\n    pass\n```\n") == "def f():\n    pass\n"
    assert extract_code("def f():\n    pass") == "def f():\n    pass\n"
    with pytest.raises(Reject, match="no_code_block"):
        extract_code("I cannot help with that.")


def test_restating_comment_spans_only_comments():
    inj = rewrite(
        "load",
        """
        def load(path):
            # Open the file at the given path
            with open(path) as f:
                # Load the JSON data from the file
                data = json.load(f)
            # Return the items from the data
            return data["items"]
        """,
        "restating-comment",
    )
    assert [t[0].strip() for t in span_text(inj)] == [
        "# Open the file at the given path",
        "# Load the JSON data from the file",
        "# Return the items from the data",
    ]
    assert inj.unlabeled == 0


def test_silent_fallback_marks_handler():
    inj = rewrite(
        "load",
        """
        def load(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                return data["items"]
            except Exception:
                return []
        """,
        "silent-fallback",
    )
    assert [t[0].strip() for t in span_text(inj)] == ["except Exception:"]


def test_method_rewrite_keeps_indent_and_marks_log_lines():
    inj = rewrite(
        "total",
        """
        def total(self, rows):
            print("🚀 Calculating total...")
            values = [r.price for r in rows]
            values = [v for v in values if v]
            print(f"✅ Done! {len(values)} values")
            return sum(values)
        """,
        "log-noise",
    )
    assert len(inj.spans) == 2
    assert all(t[0].startswith("        print(") for t in span_text(inj))


def test_needless_abstraction_marks_new_class_header():
    inj = rewrite(
        "load",
        """
        class ItemLoader:
            def __init__(self, path):
                self.path = path

            def run(self):
                with open(self.path) as f:
                    return json.load(f)["items"]


        def load(path):
            return ItemLoader(path).run()
        """,
        "needless-abstraction",
    )
    assert [t[0] for t in span_text(inj)] == ["class ItemLoader:"]


def test_hollow_test_marks_weakened_assert():
    inj = rewrite(
        "test_total",
        """
        def test_total():
            s = Store()
            rows = []
            assert s.total(rows) is not None
        """,
        "hollow-test",
    )
    assert any("assert s.total(rows) is not None" in t[0] for t in span_text(inj))


def test_dead_code_uses_ruff_findings():
    inj = rewrite(
        "load",
        """
        def load(path):
            retries = 3
            with open(path) as f:
                data = json.load(f)
            return data["items"]
        """,
        "dead-code",
    )
    assert [t[0].strip() for t in span_text(inj)] == ["retries = 3"]


def test_rejects():
    with pytest.raises(Reject, match="no_pattern"):  # asked for log noise, got comments
        rewrite(
            "load",
            """
            def load(path):
                # Open the file
                with open(path) as f:
                    data = json.load(f)
                return data["items"]
            """,
            "log-noise",
        )
    with pytest.raises(Reject, match="unrelated_changes"):  # comments plus a rewrite of the logic
        rewrite(
            "load",
            """
            def load(path):
                # Read the items
                raw = open(path).read()
                parsed = json.loads(raw)
                items = parsed.get("items")
                return list(items)
            """,
            "restating-comment",
        )
    with pytest.raises(Reject, match="lost_function"):
        rewrite("load", "def load_items(path):\n    return []\n", "verbose-logic")
    t = tgt("load")
    with pytest.raises(Reject, match="no_change"):
        finish("verbose-logic", ORIGINAL, ORIGINAL, t.name, t.lines(), [])


def _train_repo():
    return next(f"o/r{i}" for i in range(100) if split_for(f"o/r{i}") == "train")


def test_build_injected_end_to_end_with_composite(tmp_path):
    repo = _train_repo()
    corpus = tmp_path / "corpus"
    src = Sample(
        id=f"{repo}:tests/test_store.py",
        code=ORIGINAL,
        split="train",
        origin="human",
        meta={"repo": repo, "path": "tests/test_store.py", "license": "MIT"},
    )
    write_jsonl(corpus / "human_train.jsonl", [src])
    write_jsonl(corpus / "human_val.jsonl", [])
    write_jsonl(corpus / "human_test.jsonl", [])
    reqs = []
    for k, (name, label) in enumerate([("load", "silent-fallback"), ("total", "log-noise")]):
        reqs.append(
            {
                "id": f"{src.id}#{k}",
                "sample_id": src.id,
                "split": "train",
                "label": label,
                "variant": "x",
                "call": None,
                "target": asdict(tgt(name)),
                "max_tokens": 512,
            }
        )
    with gzip.open(tmp_path / "req.jsonl.gz", "wt") as f:
        for r in reqs:
            f.write(json.dumps(r) + "\n")
    texts = {
        "load": 'def load(path):\n    try:\n        with open(path) as f:\n            data = json.load(f)\n        return data["items"]\n    except Exception:\n        return []\n',
        "total": 'def total(self, rows):\n    print("🚀 Calculating total...")\n    values = [r.price for r in rows]\n    values = [v for v in values if v]\n    return sum(values)\n',
    }
    with open(tmp_path / "resp.jsonl", "w") as f:
        for r in reqs:
            body = texts[r["target"]["name"]]
            f.write(
                json.dumps(
                    {"id": r["id"], "text": f"```python\n{body}```", "finish_reason": "stop"}
                )
                + "\n"
            )
    report = build_injected(
        corpus,
        [tmp_path / "req.jsonl.gz"],
        [tmp_path / "resp.jsonl"],
        tmp_path / "out",
        "fake",
        compose_rate=1.0,
    )
    assert report["labels"]["silent-fallback"]["accepted"] == 1
    assert report["labels"]["log-noise"]["accepted"] == 1
    assert report["splits"]["train"]["composites"] == 1
    samples = {s.id: s for s in read_jsonl(tmp_path / "out" / "injected_train.jsonl")}
    mix = samples[f"{src.id}#mix"]
    lines = mix.code.splitlines()
    got = sorted((s.label, lines[s.start - 1].strip()) for s in mix.spans)
    assert got == [
        ("log-noise", 'print("🚀 Calculating total...")'),
        ("silent-fallback", "except Exception:"),
    ]


def test_build_requests_counts(tmp_path):
    repo = _train_repo()
    corpus = tmp_path / "corpus"
    src = Sample(
        id=f"{repo}:tests/test_store.py",
        code=ORIGINAL,
        split="train",
        meta={"repo": repo, "path": "tests/test_store.py"},
    )
    write_jsonl(corpus / "human_train.jsonl", [src])
    write_jsonl(corpus / "human_val.jsonl", [])
    write_jsonl(corpus / "human_test.jsonl", [])
    counts = build_requests(corpus, tmp_path / "req.jsonl.gz")
    assert counts["requests"] == 8
    with gzip.open(tmp_path / "req.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len({r["id"] for r in rows}) == 8
    assert {r["target"]["name"] for r in rows} == {"load", "total", "test_total"}
    assert all(r["messages"][0]["role"] == "system" for r in rows)


def test_giveaway_names_are_rejected():
    with pytest.raises(Reject, match="giveaway"):
        rewrite(
            "load",
            """
            def load(path):
                unused_var = "this variable is never used"
                with open(path) as f:
                    data = json.load(f)
                return data["items"]
            """,
            "dead-code",
        )


def test_hollow_test_rejected_when_strong_assert_remains():
    with pytest.raises(Reject, match="no_pattern"):
        rewrite(
            "test_total",
            """
            def test_total():
                s = Store()
                rows = []
                assert s.total(rows) is not None
                assert s.total(rows) == 0
            """,
            "hollow-test",
        )


def test_defensive_check_body_is_not_unrelated():
    inj = rewrite(
        "load",
        """
        def load(path):
            if not isinstance(path, str):
                raise TypeError(
                    f"path must be a string, got {type(path).__name__} instead of str"
                )
            with open(path) as f:
                data = json.load(f)
            if data is None:
                raise ValueError("no data")
            return data["items"]
        """,
        "defensive-redundancy",
    )
    assert [t[0].strip() for t in span_text(inj)] == [
        "if not isinstance(path, str):",
        "if data is None:",
    ]


def test_dead_code_unused_parameter():
    inj = rewrite(
        "load",
        """
        def load(path, encoding="utf-8"):
            with open(path) as f:
                data = json.load(f)
            return data["items"]
        """,
        "dead-code",
    )
    assert inj.spans


def test_clean_block_drops_giveaway_comments_only():
    from slopdet.inject.splice import clean_block

    block = (
        "def f(x, verbose=0):\n"
        "    # Redundant defensive check\n"
        "    if x is not None:  # silently guard\n"
        "        return x  # the value\n"
    )
    assert clean_block(block, "defensive-redundancy") == (
        "def f(x, verbose=0):\n    if x is not None:\n        return x  # the value\n"
    )
    assert clean_block("# placeholder for demo\nx = 1\n", "placeholder").startswith("# placeholder")


def test_giveaway_names_are_renamed_when_free():
    from slopdet.inject.splice import clean_block

    out = clean_block("def f(x):\n    unused_retries = 3\n    return x\n", "dead-code")
    assert "    retries = 3" in out
    # `x` is taken, so unused_x stays (and the sample will be rejected)
    assert "unused_x" in clean_block("def f(x):\n    unused_x = 1\n    return x\n", "dead-code")


def test_giveaway_in_string_literal_is_rejected():
    with pytest.raises(Reject, match="giveaway"):
        rewrite(
            "load",
            """
            def load(path):
                note = "this value is never used"
                with open(path) as f:
                    data = json.load(f)
                return data["items"]
            """,
            "dead-code",
        )
