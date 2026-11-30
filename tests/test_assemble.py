from slopdet.assemble import assemble, carry_over, line_mapping
from slopdet.schema import Sample, Span

ORIG = "def f(x):\n    # add one to x\n    y = x + 1\n    return y\n\n\ndef g():\n    return 2\n"
NEW = (
    "def f(x):\n    # add one to x\n    y = x + 1\n    return y\n\n\n"
    "def g():\n    print('🚀 go')\n    return 2\n"
)


def test_line_mapping_and_carry_over():
    m = line_mapping(ORIG, NEW)
    assert m[2] == 2
    assert m[8] == 9
    spans = [Span(2, 2, "restating-comment"), Span(7, 8, "needless-abstraction")]
    carried = carry_over(ORIG, NEW, spans)
    # The comment survives unchanged; g() was edited (a line inserted inside it), so its span
    # no longer maps contiguously and is dropped.
    assert [(s.start, s.end, s.label) for s in carried] == [(2, 2, "restating-comment")]


def test_assemble_merges_sources():
    human = Sample(
        "o/r:f.py",
        ORIG,
        [Span(2, 2, "restating-comment"), Span(3, 3, "dead-code")],
        "train",
        "human",
    )
    inj = Sample(
        "o/r:f.py#0", NEW, [Span(8, 8, "log-noise")], "train", "injected", {"source_id": "o/r:f.py"}
    )
    gen = Sample(
        "t@m",
        "import os\n\nx = 1\n",
        [Span(1, 1, "dead-code", source="judge")],
        "train",
        "generated",
    )
    rows, stats = assemble([inj], {human.id: human}, [gen])
    by_id = {r.id: r for r in rows}
    labs = {(s.start, s.label) for s in by_id["o/r:f.py#0"].spans}
    assert (8, "log-noise") in labs
    assert (2, "restating-comment") in labs
    assert (3, "dead-code") not in labs  # mechanical labels come from rules, not the judge
    gen_spans = by_id["t@m"].spans
    assert [(s.start, s.label) for s in gen_spans] == [(1, "dead-code")]
    assert gen_spans[0].source.startswith("ruff")
    assert stats["injected_with_silver"] == 1
