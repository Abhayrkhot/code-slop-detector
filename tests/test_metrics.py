import numpy as np
import pytest

from slopdet.metrics import auroc, evaluate, flag_rates, line_counts, match_counts, prf
from slopdet.schema import Sample, Span

L = "silent-fallback"


def test_match_counts_one_to_one():
    gold = [Span(1, 3, L), Span(10, 12, L)]
    pred = [Span(2, 2, L, score=0.9), Span(3, 4, L, score=0.8), Span(20, 20, L, score=0.7)]
    # The 0.9 prediction takes the first gold span; the 0.8 one overlaps only that span, so it
    # is a false positive; the second gold span is missed.
    assert match_counts(gold, pred, L) == (1, 2, 1)


def test_match_counts_ignores_other_labels():
    assert match_counts([Span(1, 1, L)], [Span(1, 1, "dead-code")], L) == (0, 0, 1)


def test_line_counts():
    assert line_counts([Span(1, 3, L)], [Span(3, 5, L)], L) == (1, 2, 2)


def test_prf_edges():
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)
    assert prf(1, 1, 0) == pytest.approx((0.5, 1.0, 2 / 3))


def test_auroc():
    s = np.array([0.9, 0.8, 0.1, 0.2])
    y = np.array([True, True, False, False])
    assert auroc(s, y) == 1.0
    assert auroc(np.array([0.5, 0.5]), np.array([True, False])) == 0.5
    assert auroc(s, np.array([True] * 4)) is None


def sample(i, spans, code="x = 1\n" * 20):
    return Sample(id=str(i), code=code, spans=spans)


def test_evaluate_perfect_and_clean_rate():
    gold = [
        sample(0, [Span(2, 3, L)]),
        sample(1, []),
        sample(2, [Span(5, 5, "log-noise")]),
    ]
    pred = [
        sample(0, [Span(2, 2, L, score=0.9)]),
        sample(1, [Span(7, 7, "log-noise", score=0.4)]),
        sample(2, [Span(5, 5, "log-noise", score=0.8)]),
    ]
    r = evaluate(gold, pred, n_boot=50)
    assert r["span"][L]["f1"] == 1.0
    assert r["span"]["log-noise"]["tp"] == 1
    assert r["span"]["log-noise"]["fp"] == 1
    assert set(r["labels_without_gold"]) == {
        "restating-comment",
        "needless-abstraction",
        "defensive-redundancy",
        "hollow-test",
        "reinvented-stdlib",
        "verbose-logic",
    }
    assert r["n_clean_files"] == 1
    assert r["clean_flag_rate"] == 1.0
    assert r["file_auroc"] == 1.0
    # A threshold above the false positive's score removes it.
    r2 = evaluate(gold, pred, threshold=0.5, n_boot=0)
    assert r2["clean_flag_rate"] == 0.0
    assert r2["span_macro_f1"] == 1.0


def test_evaluate_requires_predictions():
    with pytest.raises(ValueError, match="no prediction"):
        evaluate([sample(0, [])], [], n_boot=0)


def test_flag_rates():
    s = [sample(0, [Span(1, 1, L)]), sample(1, [])]
    r = flag_rates(s, [L])
    assert r["files"] == 2
    assert r["any_judgment_file_rate"] == 0.5
    assert r["labels"][L]["per_1k_lines"] == 25.0
