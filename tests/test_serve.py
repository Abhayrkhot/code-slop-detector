import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import slopdet.client as client
from slopdet.serve import make_server

CLIENT = Path(client.__file__)
INSTALL = Path(__file__).resolve().parents[1] / "scripts" / "install-hook.sh"


class FakeScanner:
    """Flags lines 2 and 5 of every file, so tests can tell changed lines from the rest."""

    name = "fake"

    def __init__(self):
        self.lines = []

    def info(self):
        return {"model": "fake", "threshold": 0.5, "labels": ["restating-comment"]}

    def scan(self, codes, lines=None):
        self.lines.append(lines)
        spans = [
            {"start": ln, "end": ln, "label": "restating-comment", "score": 0.97} for ln in (2, 5)
        ]
        return [{"spans": spans} if "(" not in c else {"error": "cannot parse"} for c in codes]


@pytest.fixture
def fake():
    return FakeScanner()


@pytest.fixture
def url(fake):
    httpd = make_server(fake, "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_changed_lines_reads_new_side_of_hunks():
    diff = "@@ -1,0 +1,3 @@\n+a\n+b\n+c\n@@ -10 +12 @@\n-x\n+y\n@@ -20,2 +23,0 @@\n-p\n-q\n"
    assert client.changed_lines(diff) == {1, 2, 3, 12}


def test_service_roundtrip_and_errors(url):
    assert client.health(url)["model"] == "fake"
    res = client.scan(url, [("a.py", "x = 1\n"), ("b.py", "def (\n")])
    assert [r["path"] for r in res] == ["a.py", "b.py"]
    assert [s["start"] for s in res[0]["spans"]] == [2, 5]
    assert res[1]["error"] == "cannot parse"
    for path, body in (("/scan", b'{"files": "nope"}'), ("/other", b"{}")):
        req = urllib.request.Request(url + path, data=body)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == (400 if path == "/scan" else 404)


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q")
    (r / "a.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n")
    git(r, "add", "a.py")
    git(r, "commit", "-q", "-m", "init")
    (r / "a.py").write_text("a = 1\nb = 20\nc = 3\nd = 4\ne = 5\n")  # only line 2 changes
    git(r, "add", "a.py")
    return r


def run_hook(repo, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SLOPDET_")}
    return subprocess.run(
        [sys.executable, str(CLIENT)],
        cwd=repo,
        env={**clean, **env},
        capture_output=True,
        text=True,
    )


def test_hook_reports_only_changed_lines_and_warns(repo, url, fake):
    p = run_hook(repo, SLOPDET_URL=url)
    assert p.returncode == 0
    assert fake.lines[-1] == [{2}]  # the service is asked to tag only the edited line's window
    assert "a.py:2  restating-comment  0.97  b = 20" in p.stderr
    assert "a.py:5" not in p.stderr
    assert "warning only" in p.stderr


def test_hook_block_scope_skip_and_unreachable(repo, url):
    assert run_hook(repo, SLOPDET_URL=url, SLOPDET_BLOCK="true").returncode == 1
    assert "a.py:5" in run_hook(repo, SLOPDET_URL=url, SLOPDET_SCOPE="file").stderr
    skipped = run_hook(repo, SLOPDET_URL=url, SLOPDET_SKIP="1", SLOPDET_BLOCK="1")
    assert (skipped.returncode, skipped.stderr) == (0, "")
    down = run_hook(repo, SLOPDET_URL="http://127.0.0.1:9", SLOPDET_BLOCK="1")
    assert down.returncode == 0
    assert "unreachable" in down.stderr


def test_installer_keeps_existing_hook_and_commit_runs_both(repo, url):
    hooks = repo / ".git" / "hooks"
    old = hooks / "pre-commit"
    old.write_text("#!/bin/sh\necho old-hook-ran >&2\n")
    old.chmod(0o755)
    subprocess.run(["bash", str(INSTALL), str(repo)], check=True, capture_output=True)
    assert "slopdet pre-commit hook" in old.read_text()
    assert (hooks / "pre-commit.local").exists()
    git(repo, "config", "slopdet.url", url)
    p = git(repo, "commit", "-m", "change b")
    assert "old-hook-ran" in p.stderr
    assert "a.py:2" in p.stderr
    subprocess.run(
        ["bash", str(INSTALL), "--uninstall", str(repo)], check=True, capture_output=True
    )
    assert old.read_text().startswith("#!/bin/sh\necho old-hook-ran")
    assert not (hooks / "pre-commit.local").exists()


def test_scan_paths_skips_virtualenvs(tmp_path, url, capsys):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_text("a = 1\nb = 2\n")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "lib.py").write_text("x = 1\n")
    assert client.scan_paths([str(tmp_path)], url) == 1
    out = capsys.readouterr()
    assert "m.py:2  restating-comment" in out.out
    assert "lib.py" not in out.out
    assert "2 span(s) in 1 file(s)" in out.err


def test_exported_model_maps_spans_to_original_lines(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from slopdet.serve import Scanner, export
    from slopdet.tagger.data import LABELS
    from slopdet.tagger.model import LineTagger
    from slopdet.tagger.train import TrainConfig, save

    try:
        transformers.AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")
    cfg = transformers.ModernBertConfig(
        vocab_size=50368,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=1024,
    )
    save(LineTagger.from_config(cfg, len(LABELS)), TrainConfig(max_len=128), 0.5, tmp_path / "c.pt")
    export(tmp_path / "c.pt", tmp_path / "m", threshold=0.0)  # threshold 0 flags every line
    assert json.loads((tmp_path / "m" / "tokenizer" / "tokenizer_config.json").read_text())
    scanner = Scanner(tmp_path / "m", threads=1)
    assert scanner.info()["threshold"] == 0.0
    # ruff keeps two of the four blank lines, so `y = 2` is line 4 in canonical form, 6 here
    ok, bad = scanner.scan(["x=1\n\n\n\n\ny = 2\n", "def (:\n"])
    assert bad == {"error": "cannot parse"}
    assert {s["label"] for s in ok["spans"]} == set(LABELS)
    assert {(s["start"], s["end"]) for s in ok["spans"]} == {(1, 6)}


def test_hook_skips_deletion_only_changes(repo, url, fake):
    git(repo, "commit", "-q", "-m", "b")
    (repo / "a.py").write_text("a = 1\nb = 20\nc = 3\nd = 4\n")  # delete the last line
    git(repo, "add", "a.py")
    p = run_hook(repo, SLOPDET_URL=url, SLOPDET_BLOCK="1")
    assert (p.returncode, p.stderr) == (0, "")
    assert fake.lines == []


def test_exported_model_tags_only_requested_windows(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from slopdet.serve import Scanner, export
    from slopdet.tagger.model import LineTagger
    from slopdet.tagger.train import LABELS, TrainConfig, save

    try:
        transformers.AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")
    cfg = transformers.ModernBertConfig(
        vocab_size=50368,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=1024,
    )
    save(LineTagger.from_config(cfg, len(LABELS)), TrainConfig(max_len=64), 0.5, tmp_path / "c.pt")
    export(tmp_path / "c.pt", tmp_path / "m", threshold=0.0)
    scanner = Scanner(tmp_path / "m", threads=1)
    code = "".join(f"value_{i} = {i}\n" for i in range(1, 61))  # several 64-token windows
    (whole,) = scanner.scan([code])
    (part,) = scanner.scan([code], [{55}])
    assert {(s["start"], s["end"]) for s in whole["spans"]} == {(1, 60)}
    (span,) = {(s["start"], s["end"]) for s in part["spans"]}
    assert 1 < span[0] <= 55 <= span[1] == 60
    (none,) = scanner.scan([code], [set()])
    assert none == {"spans": []}
