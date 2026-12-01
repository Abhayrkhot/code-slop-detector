import pytest

from slopdet.labels import JUDGMENT, LABEL_IDS, MECHANICAL, MODEL_TARGETS
from slopdet.schema import Sample, Span, read_jsonl, write_jsonl


def test_taxonomy_partitions():
    assert set(JUDGMENT) | set(MECHANICAL) == set(LABEL_IDS)
    assert not set(JUDGMENT) & set(MECHANICAL)
    assert len(JUDGMENT) == 8
    assert "hallucinated-import" not in MODEL_TARGETS


def test_span_validation():
    with pytest.raises(ValueError, match="unknown label"):
        Span(1, 2, "not-a-label")
    with pytest.raises(ValueError, match="bad span"):
        Span(3, 2, "dead-code")
    assert Span(1, 3, "dead-code").overlaps(Span(3, 5, "dead-code"))
    assert not Span(1, 2, "dead-code").overlaps(Span(3, 5, "dead-code"))


def test_jsonl_roundtrip(tmp_path):
    s = Sample(
        id="a",
        code="x = 1\nprint(x)\n",
        spans=[Span(2, 2, "log-noise", score=0.5, source="rule:x")],
        split="test",
        origin="human",
        meta={"repo": "o/r"},
    )
    p = tmp_path / "s.jsonl"
    assert write_jsonl(p, [s]) == 1
    (back,) = list(read_jsonl(p))
    assert back == s
    assert back.n_lines() == 2


def test_read_jsonl_reads_gzip(tmp_path):
    import gzip

    from slopdet.schema import read_jsonl, write_jsonl

    rows = [Sample(id="a", code="x = 1\n", spans=[Span(1, 1, "dead-code")])]
    write_jsonl(tmp_path / "s.jsonl", rows)
    (tmp_path / "s.jsonl.gz").write_bytes(gzip.compress((tmp_path / "s.jsonl").read_bytes()))
    assert [s.id for s in read_jsonl(tmp_path / "s.jsonl.gz")] == ["a"]
