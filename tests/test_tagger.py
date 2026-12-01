import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from slopdet.schema import Sample, Span  # noqa: E402
from slopdet.tagger.data import LABELS, collate, encode, encode_many, injected_lines  # noqa: E402
from slopdet.tagger.model import LineTagger  # noqa: E402
from slopdet.tagger.train import (  # noqa: E402
    TrainConfig,
    batches,
    line_probs,
    load,
    save,
    spans_at,
    to_predictions,
    train,
)


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")


def tiny_model():
    cfg = transformers.ModernBertConfig(
        vocab_size=50368,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=1024,
    )
    return LineTagger.from_config(cfg, len(LABELS))


CODE = "def f(x):\n    print('🚀 Starting...')\n\n    y = x + 1\n    return y\n"


def sample(i=0, noisy=True):
    spans = [Span(2, 2, "log-noise")] if noisy else []
    code = CODE if noisy else CODE.replace("    print('🚀 Starting...')\n", "    z = 2\n")
    return Sample(id=f"s{i}", code=code, spans=spans, split="train")


def test_encode_aligns_lines(tokenizer):
    (w,) = encode(sample(), tokenizer, max_len=256)
    assert w.lines.tolist() == [1, 2, 4, 5]  # blank line 3 has no tokens
    assert w.line_ids[0] == -1
    assert w.line_ids[-1] == -1
    assert max(w.line_ids) == 3
    j = LABELS.index("log-noise")
    assert [row[j] for row in w.labels] == [0.0, 1.0, 0.0, 0.0]


def test_encode_splits_long_files_on_line_boundaries(tokenizer):
    code = "".join(f"value_{i} = compute_something({i})\n" for i in range(200))
    ws = encode(Sample(id="x", code=code), tokenizer, max_len=128)
    assert len(ws) > 1
    assert [ln for w in ws for ln in w.lines.tolist()] == list(range(1, 201))
    assert all(len(w.input_ids) <= 128 for w in ws)


def test_forward_shapes(tokenizer):
    ws = encode(sample(), tokenizer, 256) + encode(sample(1, noisy=False), tokenizer, 256)
    b = collate(ws, tokenizer.pad_token_id)
    logits, file_logit, valid = tiny_model()(
        b["input_ids"], b["attention_mask"], b["line_ids"], b["n_lines"]
    )
    assert logits.shape == (2, 4, len(LABELS))
    assert file_logit.shape == (2,)
    assert valid.sum().item() == 8


def test_spans_at_bridges_blank_lines():
    j = LABELS.index("restating-comment")
    probs = {ln: [0.0] * len(LABELS) for ln in (1, 2, 4, 5)}
    for ln in (2, 4):
        probs[ln][j] = 0.9
    spans = spans_at(probs, "a\nb\n\nc\nd\n", 0.5)
    assert [(s.start, s.end, s.label) for s in spans] == [(2, 4, "restating-comment")]
    assert spans[0].score == pytest.approx(0.9)


def test_batches_respect_token_budget(tokenizer):
    ws = [w for i in range(20) for w in encode(sample(i), tokenizer, 256)]
    bs = batches(ws, 64, None)
    assert sum(len(b) for b in bs) == 20
    assert all(max(len(w.input_ids) for w in b) * len(b) <= 64 or len(b) == 1 for b in bs)


def test_train_overfits_tiny_set_and_roundtrips(tmp_path, tokenizer):
    from slopdet.schema import write_jsonl

    data = [sample(i, noisy=i % 2 == 0) for i in range(16)]
    write_jsonl(tmp_path / "train.jsonl", data)
    write_jsonl(tmp_path / "val.jsonl", data[:6])
    cfg = TrainConfig(
        train=[str(tmp_path / "train.jsonl")],
        val=str(tmp_path / "val.jsonl"),
        out_dir=str(tmp_path / "run"),
        max_len=128,
        batch_tokens=512,
        lr=3e-3,
        head_lr=3e-3,
        epochs=12,
        warmup=0.0,
        bf16=False,
    )
    torch.manual_seed(0)
    summary = train(cfg, model=tiny_model(), tokenizer=tokenizer)
    assert summary["best"]["span_macro_f1"] == 1.0
    model, tok, ckpt = load(tmp_path / "run" / "best.pt", device="cpu")
    probs = line_probs(model, tok, data[:2], 128, 512, bf16=False)
    preds = to_predictions(data[:2], probs, ckpt["threshold"])
    assert [(s.start, s.label) for s in preds[0].spans] == [(2, "log-noise")]
    assert preds[1].spans == []
    assert preds[0].meta["file_score"] > preds[1].meta["file_score"]
    save(model, TrainConfig(), 0.5, tmp_path / "again.pt")


def test_uncertain_spans_are_masked_not_negative(tokenizer):
    j = LABELS.index("log-noise")
    k = LABELS.index("restating-comment")
    s = Sample(
        id="u",
        code=CODE,
        spans=[Span(2, 2, "log-noise"), Span(4, 5, "restating-comment", score=0.6667)],
    )
    (w,) = encode(s, tokenizer, 256)
    assert [row[j] for row in w.labels] == [0.0, 1.0, 0.0, 0.0]
    assert [row[k] for row in w.labels] == [0.0, 0.0, 0.0, 0.0]
    assert [row[k] for row in w.weights] == [1.0, 1.0, 0.0, 0.0]  # lines 4-5 masked
    assert all(row[j] == 1.0 for row in w.weights)


def test_encode_many_matches_encode(tokenizer):
    code = "".join(f"value_{i} = compute_something({i})\n" for i in range(200))
    samples = [sample(i, noisy=i % 2 == 0) for i in range(5)] + [Sample(id="long", code=code)]
    one = [w for s in samples for w in encode(s, tokenizer, 128)]
    many = list(encode_many(samples, tokenizer, 128, batch=4))
    assert len(one) == len(many)
    for a, b in zip(one, many, strict=True):
        assert a.sample_id == b.sample_id
        assert a.input_ids.tolist() == b.input_ids.tolist()
        assert a.line_ids.tolist() == b.line_ids.tolist()
        assert a.labels.tolist() == b.labels.tolist()


def test_injected_samples_keep_only_windows_with_the_injection(tokenizer):
    code = "".join(f"value_{i} = compute_something({i})\n" for i in range(200))
    spans = [
        Span(150, 151, "verbose-logic", source="inject"),
        Span(10, 10, "log-noise", 0.67, "judge"),
    ]
    inj = Sample(id="i", code=code, spans=spans, origin="injected")
    assert injected_lines(inj) == {150, 151}
    assert injected_lines(Sample(id="h", code=code, spans=spans, origin="human")) is None
    every = list(encode_many([inj], tokenizer, 128))
    kept = list(encode_many([inj], tokenizer, 128, keep=injected_lines))
    assert len(every) > 1
    assert len(kept) == 1
    assert 150 in kept[0].lines.tolist()


def test_forward_under_bf16_autocast(tokenizer):
    ws = encode(sample(), tokenizer, 256) + encode(sample(1, noisy=False), tokenizer, 256)
    b = collate(ws, tokenizer.pad_token_id)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits, file_logit, _valid = tiny_model()(
            b["input_ids"], b["attention_mask"], b["line_ids"], b["n_lines"]
        )
    assert torch.isfinite(logits.float()).all()
    assert torch.isfinite(file_logit.float()).all()


def test_origin_filter_applies_to_training_reads(tmp_path):
    import random

    from slopdet.schema import write_jsonl
    from slopdet.tagger.train import _iter, _read

    rows = [
        Sample(id=f"{o}{i}", code="x = 1\n", origin=o)
        for i in range(3)
        for o in ("human", "injected", "generated")
    ]
    path = tmp_path / "train.jsonl"
    write_jsonl(path, rows)
    assert len(list(_iter([str(path)]))) == 9
    real = list(_iter([str(path)], ("human", "generated")))
    assert {s.origin for s in real} == {"human", "generated"}
    assert len(real) == 6
    picked = _read([str(path)], 2, random.Random(0), ("injected",))
    assert len(picked) == 2
    assert all(s.origin == "injected" for s in picked)
