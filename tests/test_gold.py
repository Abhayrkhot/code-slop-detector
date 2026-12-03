import json
import threading
import urllib.error
import urllib.request

import pytest

from slopdet.gold import (
    LabelStore,
    agreement,
    answered,
    gold_samples,
    kappa,
    make_list,
    read_labels,
    write_list,
)
from slopdet.labels import JUDGMENT
from slopdet.schema import Sample, Span


def pools(n_seen=6, n_unseen=7, n_human=9):
    ai = [
        Sample(f"gen-s{i}", f"a = {i}\nb = 2\n", meta={"test_only_family": False})
        for i in range(n_seen)
    ]
    ai += [
        Sample(f"gen-u{i}", f"c = {i}\n", meta={"test_only_family": True}) for i in range(n_unseen)
    ]
    human = [Sample(f"repo/h{i}.py", "x = 1\ny = 2\nz = 3\n") for i in range(n_human)]
    return ai, human


def test_gold_list_is_interleaved_balanced_and_deterministic():
    rows, code = make_list(*pools(), per_stratum=4)
    assert [r["stratum"] for r in rows[:6]] == ["ai-seen", "ai-unseen", "human"] * 2
    assert [r["order"] for r in rows] == list(range(1, 13))
    assert len({r["id"] for r in rows}) == 12
    assert set(code) == {r["id"] for r in rows}
    again, _ = make_list(*pools(), per_stratum=4)
    assert again == rows
    with pytest.raises(ValueError, match="fewer than"):
        make_list(*pools(n_seen=3), per_stratum=4)


@pytest.fixture
def store(tmp_path):
    rows, code = make_list(*pools(), per_stratum=2)
    write_list(rows, code, tmp_path)
    with pytest.raises(FileExistsError):
        write_list(rows, code, tmp_path)
    return LabelStore(tmp_path)


def test_store_saves_validates_and_hides_ids(store):
    f = store.file("abhay", 3)
    assert set(f) == {"order", "code", "spans", "status"}  # nothing that names the source
    assert store.progress("abhay")["next"] == 1
    store.save("abhay", 1, [{"start": 1, "end": 1, "label": "restating-comment"}], "labeled", 12.5)
    store.save("abhay", 2, [], "skipped", 3)
    p = store.progress("abhay")
    assert (p["done"], p["skipped"], p["next"]) == (1, 1, 3)  # done counts labeled files only
    store.save("abhay", 1, [], "labeled", 4)  # relabel: the last record wins
    assert store.file("abhay", 1)["spans"] == []
    with pytest.raises(ValueError, match="bad span"):
        store.save("abhay", 3, [{"start": 1, "end": 9, "label": "log-noise"}], "labeled", 1)
    with pytest.raises(ValueError, match="bad span"):
        store.save("abhay", 3, [{"start": 1, "end": 1, "label": "dead-code"}], "labeled", 1)
    with pytest.raises(ValueError, match="annotator"):
        store.progress("Bad Name")
    assert store.progress("other")["done"] == 0  # annotators never share labels


def test_gold_samples_keep_labeled_files_in_order(store, tmp_path):
    store.save("abhay", 3, [{"start": 2, "end": 3, "label": "log-noise"}], "labeled", 1)
    store.save("abhay", 1, [], "labeled", 1)
    store.save("abhay", 2, [], "skipped", 1)
    gs = gold_samples(tmp_path, "abhay")
    assert [g.meta["order"] for g in gs] == [1, 3]
    assert gs[1].spans == [Span(2, 3, "log-noise", 1.0, "gold")]
    assert gs[1].origin == "human"
    assert len(read_labels(tmp_path / "labels" / "abhay.jsonl")) == 3


def test_kappa_and_agreement():
    assert kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert kappa([True, True], [True, True]) is None
    code = "a = 1\nb = 2\nc = 3\n"
    a = [
        Sample("f1", code, [Span(1, 1, "log-noise")]),
        Sample("f2", code, []),
        Sample("f3", code, []),
    ]
    b = [
        Sample("f1", code, [Span(1, 2, "log-noise")]),
        Sample("f2", code, [Span(3, 3, "verbose-logic")]),
    ]
    res = agreement(a, b, n_boot=0)
    assert res["files"] == 2  # only files both labeled
    assert res["per_label"]["log-noise"]["span_f1"] == 1.0
    assert res["any_slop_kappa"] == 0.0


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.read()


def test_label_server_roundtrip(store):
    from slopdet.label_server import make_server

    httpd = make_server(store, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"Slop gold labeling" in get(base + "/")
        meta = json.loads(get(base + "/api/meta"))
        assert [lab["id"] for lab in meta["labels"]] == list(JUDGMENT)
        assert [lab["key"] for lab in meta["labels"]] == [str(i) for i in range(1, 9)]
        f = json.loads(get(base + "/api/file?a=abhay&order=2"))
        assert "id" not in f
        body = {
            "a": "abhay",
            "order": 2,
            "spans": [{"start": 1, "end": 1, "label": "log-noise"}],
            "status": "labeled",
            "seconds": 5,
        }
        req = urllib.request.Request(base + "/api/save", data=json.dumps(body).encode())
        res = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert res["progress"]["done"] == 1
        assert res["saved"]["spans"] == [{"start": 1, "end": 1, "label": "log-noise"}]
        bad = urllib.request.Request(
            base + "/api/save", data=json.dumps({**body, "status": "maybe"}).encode()
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad, timeout=5)
        assert e.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_answered_counts_labeled_and_skipped_within_target(store, tmp_path):
    store.save("abhay", 1, [], "labeled", 1)
    store.save("abhay", 2, [], "skipped", 1)
    store.save("abhay", 5, [], "labeled", 1)
    assert answered(tmp_path, "abhay", target=3) == 2
    assert answered(tmp_path, "abhay", target=6) == 3
    assert answered(tmp_path, "nobody", target=6) == 0


def test_gold_samples_use_only_the_target_prefix(store, tmp_path):
    for order in (1, 2, 5):
        store.save("abhay", order, [], "labeled", 1)
    assert [g.meta["order"] for g in gold_samples(tmp_path, "abhay", target=3)] == [1, 2]
    p = store.progress("abhay")
    assert p["target_answered"] == 3  # the store's TARGET (300) covers this whole 6-file list
