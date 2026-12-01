from slopdet.judge import build_messages, parse_spans


def test_build_messages_numbers_lines():
    msgs = build_messages("x = 1\nprint(x)\n")
    assert msgs[0]["role"] == "system"
    assert "   1 | x = 1" in msgs[1]["content"]
    assert "   2 | print(x)" in msgs[1]["content"]
    assert "hallucinated-import" not in msgs[1]["content"]


def test_parse_plain_json():
    spans = parse_spans('[{"start": 2, "end": 3, "label": "log-noise"}]', 10)
    assert [(s.start, s.end, s.label) for s in spans] == [(2, 3, "log-noise")]


def test_parse_after_reasoning_and_filters_bad_items():
    text = (
        "analysis Let me look at [1, 2] first...assistantfinal"
        '[{"start": 4, "end": 2, "label": "silent-fallback"},'
        ' {"start": 99, "end": 100, "label": "log-noise"},'
        ' {"start": 1, "label": "not-a-label"},'
        ' {"start": 5, "end": 50, "label": "dead-code"},'
        ' {"start": 3, "end": 3, "label": "hallucinated-import"}]'
    )
    spans = parse_spans(text, 10)
    assert [(s.start, s.end, s.label) for s in spans] == [
        (4, 4, "silent-fallback"),
        (5, 10, "dead-code"),
    ]


def test_parse_empty_and_missing():
    assert parse_spans("No slop here. []", 5) == []
    assert parse_spans("I could not decide.", 5) is None


def test_confidence_becomes_score():
    spans = parse_spans(
        '[{"start": 1, "end": 1, "label": "log-noise", "confidence": 3},'
        ' {"start": 2, "end": 2, "label": "log-noise", "confidence": 1},'
        ' {"start": 3, "end": 3, "label": "log-noise"}]',
        5,
    )
    assert [round(s.score, 2) for s in spans] == [1.0, 0.33, 0.67]


def test_parse_is_fast_on_long_text_with_stray_braces():
    import time

    text = (
        "analysis "
        + "[ {a} } {b} " * 3000
        + 'assistantfinal[{"start": 1, "end": 1, "label": "log-noise"}]'
    )
    t0 = time.time()
    spans = parse_spans(text, 5)
    assert time.time() - t0 < 1.0
    assert [(s.start, s.label) for s in spans] == [(1, "log-noise")]
    t0 = time.time()
    assert parse_spans("[ {x} } " * 3000, 5) is None
    assert time.time() - t0 < 1.0
