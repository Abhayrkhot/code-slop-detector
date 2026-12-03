"""Command-line entry point: `slopdet <command>`."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import typer

from slopdet.labels import JUDGMENT, LABEL_IDS

app = typer.Typer(no_args_is_help=True, add_completion=False)
corpus_app = typer.Typer(no_args_is_help=True, help="Build the human corpus.")
app.add_typer(corpus_app, name="corpus")
inject_app = typer.Typer(no_args_is_help=True, help="Inject slop with a teacher model (M3).")
app.add_typer(inject_app, name="inject")
gold_app = typer.Typer(no_args_is_help=True, help="The human-labeled gold set (M5).")
app.add_typer(gold_app, name="gold")


@corpus_app.command("fetch")
def corpus_fetch(
    lock: Path = Path("data/repos.lock.jsonl"),
    raw: Path = Path("data/raw"),
    workers: int = 8,
) -> None:
    """Download each pinned repo's Python files (streamed, never extracted)."""
    from slopdet.corpus import fetch_all

    status = fetch_all(lock, raw, workers)
    typer.echo(json.dumps(dict(status)))


@corpus_app.command("build")
def corpus_build(
    lock: Path = Path("data/repos.lock.jsonl"),
    raw: Path = Path("data/raw"),
    out: Path = Path("data/corpus"),
    stats: Path = Path("results/corpus/stats.json"),
    workers: int = 8,
) -> None:
    """Filter, format, deduplicate and split the fetched files."""
    from slopdet.canon import ruff_bin
    from slopdet.corpus import CUTOFF_NOTE, build_all

    result = build_all(lock, raw, out, workers)
    ver = subprocess.run([ruff_bin(), "--version"], capture_output=True, text=True).stdout.strip()
    result = {"cutoff": CUTOFF_NOTE, "formatter": ver, **result}
    _write_json(stats, result)
    typer.echo(json.dumps(result["splits"]))


@inject_app.command("requests")
def inject_requests(
    corpus: Path = Path("data/corpus"),
    out: Path = Path("data/inject/requests.jsonl.gz"),
    seed: int = 0,
    limit: int = 0,
    splits: str = typer.Option("train,val,test", help="comma-separated splits"),
    skip_from: list[Path] = typer.Option([], help="request files whose source files to skip"),
    per_file: int = typer.Option(0, help="requests per file (0: the per-split default)"),
) -> None:
    """Write one teacher request per (file, function, label) choice."""
    import gzip

    from slopdet.inject.pipeline import build_requests, iter_jsonl

    skip = frozenset(r["sample_id"] for p in skip_from for r in iter_jsonl(p))
    counts = build_requests(corpus, out, seed, tuple(splits.split(",")), skip, per_file)
    if limit:  # a pilot subset, spread over the whole file
        with gzip.open(out, "rb") as f:
            rows = f.readlines()
        step = max(1, len(rows) // limit)
        pilot = out.with_name(out.name.replace(".jsonl.gz", f"_pilot{limit}.jsonl.gz"))
        with gzip.open(pilot, "wb") as f:
            f.writelines(rows[::step][:limit])
        typer.echo(f"pilot: {pilot}")
    typer.echo(json.dumps(dict(sorted(counts.items()))))


@inject_app.command("build")
def inject_build(
    requests: list[Path] = typer.Option(
        [Path("data/inject/requests.jsonl.gz"), Path("data/inject/requests_v2.jsonl.gz")]
    ),
    responses: list[Path] = typer.Option(
        [Path("data/inject/responses.jsonl"), Path("data/inject/responses_v2.jsonl")]
    ),
    corpus: Path = Path("data/corpus"),
    out: Path = Path("data/injected"),
    report: Path = Path("results/injection/report.json"),
    teacher: str = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8",
) -> None:
    """Splice teacher rewrites into their files, validate them and write labeled samples."""
    from slopdet.inject.pipeline import build_injected

    res = build_injected(corpus, requests, responses, out, teacher)
    _write_json(report, res)
    typer.echo(json.dumps(res["splits"]))


real_app = typer.Typer(no_args_is_help=True, help="Real AI-written code and judge labels (M4).")
app.add_typer(real_app, name="real")


@real_app.command("describe")
def real_describe(
    corpus: Path = Path("data/corpus"),
    out: Path = Path("data/real/describe.jsonl.gz"),
    seed: int = 0,
) -> None:
    """Teacher requests that turn human functions and files into task descriptions."""
    from slopdet.realgen import build_describe_requests

    out.parent.mkdir(parents=True, exist_ok=True)
    typer.echo(json.dumps(dict(sorted(build_describe_requests(corpus, out, seed).items()))))


@real_app.command("generate")
def real_generate(
    describe: Path = Path("data/real/describe.jsonl.gz"),
    responses: Path = Path("data/real/describe_responses.jsonl"),
    out: Path = Path("data/real/gen_requests"),
    seed: int = 0,
) -> None:
    """One generation request file per model, from the task descriptions."""
    from slopdet.realgen import build_generation_requests

    counts = build_generation_requests(describe, responses, out, seed)
    typer.echo(json.dumps(dict(sorted(counts.items()))))


@real_app.command("build")
def real_build(
    requests: Path = Path("data/real/gen_requests"),
    responses: Path = Path("data/real/gen_responses"),
    out: Path = Path("data/real"),
    report: Path = Path("results/real/generation.json"),
) -> None:
    """Canonicalize and filter generated code into samples."""
    from slopdet.realgen import build_generated

    res = build_generated(requests, responses, out)
    _write_json(report, res)
    typer.echo(json.dumps(res["splits"]))


@real_app.command("judge-requests")
def real_judge_requests(
    samples: list[Path] = typer.Argument(..., help="sample JSONL files to label"),
    out: Path = typer.Option(..., help="judge requests (.jsonl.gz)"),
) -> None:
    """Judge requests for every sample in the given files."""
    from slopdet.realgen import build_judge_requests
    from slopdet.schema import read_jsonl

    rows = [s for p in samples for s in read_jsonl(p)]
    out.parent.mkdir(parents=True, exist_ok=True)
    typer.echo(f"{build_judge_requests(rows, out)} judge requests -> {out}")


@real_app.command("apply-judge")
def real_apply_judge(
    samples: Path,
    responses: Path,
    out: Path,
    source: str = "judge",
    min_confidence: int = typer.Option(1, help="keep judge spans with confidence >= this (1-3)"),
) -> None:
    """Attach judge spans to samples (unparseable answers are dropped and counted)."""
    from slopdet.realgen import apply_judge
    from slopdet.schema import read_jsonl, write_jsonl

    labeled, stats = apply_judge(list(read_jsonl(samples)), responses, source, min_confidence)
    write_jsonl(out, labeled)
    typer.echo(json.dumps(dict(stats)))


@app.command("assemble")
def assemble_cmd(
    injected: list[Path] = typer.Option(..., help="injected sample files"),
    human_judged: list[Path] = typer.Option(..., help="judge-labeled human files"),
    others: list[Path] = typer.Option([], help="judge-labeled generated or human files to include"),
    out: Path = typer.Option(..., help="output samples JSONL"),
    stats: Path = typer.Option(..., help="label-source counts JSON"),
) -> None:
    """Merge injected, judge and rule labels into one training file (M6)."""
    from slopdet.assemble import assemble
    from slopdet.schema import read_jsonl, write_jsonl

    human = {s.id: s for p in human_judged for s in read_jsonl(p)}
    rows, counts = assemble(
        [s for p in injected for s in read_jsonl(p)],
        human,
        [s for p in others for s in read_jsonl(p)],
    )
    write_jsonl(out, rows)
    _write_json(stats, counts)
    typer.echo(json.dumps(counts))


@app.command("train")
def train_cmd(config: Path = typer.Argument(..., help="TrainConfig as JSON")) -> None:
    """Train the line tagger (M6). Needs the `train` dependency group or the vLLM image."""
    import os

    from slopdet.tagger.train import TrainConfig, train

    # Paths may use environment variables ($SLOP_ROOT on Explorer) so configs hold no user paths.
    cfg = TrainConfig(**json.loads(os.path.expandvars(config.read_text())))
    summary = train(cfg)
    typer.echo(json.dumps(summary["best"]))


@app.command("predict")
def predict_cmd(
    ckpt: Path,
    samples: Path,
    out: Path,
    threshold: float = typer.Option(-1.0, help="defaults to the checkpoint's val threshold"),
    threshold_file: Path = typer.Option(None, help="JSON from select-threshold; overrides both"),
    batch_tokens: int = 32768,
) -> None:
    """Tagger predictions for samples, as spans at the operating threshold."""
    from slopdet.schema import read_jsonl, write_jsonl
    from slopdet.tagger.train import line_probs, load, to_predictions

    model, tok, meta = load(ckpt)
    rows = list(read_jsonl(samples))
    max_len = int(meta["config"]["max_len"])
    probs = line_probs(model, tok, rows, max_len, batch_tokens, bool(meta["config"]["bf16"]))
    t = meta["threshold"] if threshold < 0 else threshold
    if threshold_file is not None:
        t = float(json.loads(threshold_file.read_text())["threshold"])
    n = write_jsonl(out, to_predictions(rows, probs, t))
    typer.echo(f"wrote {n} predictions at threshold {t} to {out}")


@app.command("select-threshold")
def select_threshold_cmd(
    ckpt: Path,
    val: Path,
    out: Path,
    max_samples: int = typer.Option(0, help="0 uses every val sample"),
    batch_tokens: int = 32768,
) -> None:
    """Re-choose the operating threshold on val over the full grid (no training)."""
    from slopdet.metrics import evaluate
    from slopdet.schema import read_jsonl
    from slopdet.tagger.train import choose_threshold, line_probs, load, to_predictions

    model, tok, meta = load(ckpt)
    rows = list(read_jsonl(val))
    if max_samples:
        rows = rows[:max_samples]
    probs = line_probs(
        model, tok, rows, int(meta["config"]["max_len"]), batch_tokens, bool(meta["config"]["bf16"])
    )
    t, grid = choose_threshold(rows, probs)
    res = evaluate(rows, to_predictions(rows, probs, t), n_boot=0)
    report = {
        "ckpt": str(ckpt),
        "val": str(val),
        "n_files": len(rows),
        "checkpoint_threshold": meta["threshold"],
        "threshold": t,
        "span_macro_f1": res["span_macro_f1"],
        "line_macro_f1": res["line_macro_f1"],
        "file_auroc": res["file_auroc"],
        "per_label_span_f1": {k: v["f1"] for k, v in res["span"].items()},
        "grid": grid,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    typer.echo(json.dumps(report))


def _rules_batch(codes: list[str]) -> list[list[dict]]:
    from slopdet.rules import run_rules_many

    return [[s.to_json() for s in spans] for spans in run_rules_many(codes)]


@app.command("rules")
def rules_cmd(
    inp: Path = typer.Argument(..., help="samples JSONL"),
    out: Path = typer.Argument(..., help="predictions JSONL (B0)"),
    workers: int = 8,
    batch: int = 400,
) -> None:
    """Run baseline B0 (ruff + AST + comment rules) over samples."""
    from slopdet.schema import Sample, Span, read_jsonl, write_jsonl

    samples = list(read_jsonl(inp))
    chunks = [samples[i : i + batch] for i in range(0, len(samples), batch)]
    preds: list[Sample] = []
    with ProcessPoolExecutor(workers) as ex:
        for chunk, spans in zip(
            chunks, ex.map(_rules_batch, [[s.code for s in c] for c in chunks]), strict=True
        ):
            for s, sp in zip(chunk, spans, strict=True):
                preds.append(
                    Sample(
                        id=s.id,
                        code=s.code,
                        spans=[Span.from_json(d) for d in sp],
                        split=s.split,
                        origin=s.origin,
                        meta={**s.meta, "predictor": "B0"},
                    )
                )
    n = write_jsonl(out, preds)
    typer.echo(f"wrote {n} predictions to {out}")


@app.command("eval")
def eval_cmd(
    gold: Path,
    pred: Path,
    out: Path = typer.Option(..., help="metrics JSON"),
    labels: str = typer.Option("judgment", help="judgment | all | comma-separated ids"),
    threshold: float = 0.0,
    n_boot: int = 1000,
) -> None:
    """Score predictions against gold spans (docs/protocol.md metrics)."""
    from slopdet.metrics import evaluate
    from slopdet.schema import read_jsonl

    labs = _labels(labels)
    res = evaluate(list(read_jsonl(gold)), list(read_jsonl(pred)), labs, threshold, n_boot)
    _write_json(out, res)
    typer.echo(json.dumps({k: res[k] for k in ("n_files", "span_macro_f1", "clean_flag_rate")}))


@app.command("flags")
def flags_cmd(
    pred: Path,
    out: Path = typer.Option(..., help="flag-rate JSON"),
    labels: str = "all",
) -> None:
    """Flag rates for predictions on unlabeled code."""
    from slopdet.metrics import flag_rates
    from slopdet.schema import read_jsonl

    res = flag_rates(list(read_jsonl(pred)), _labels(labels))
    _write_json(out, res)
    typer.echo(json.dumps({"files": res["files"], "any": res["any_judgment_file_rate"]}))


@app.command("check")
def check_cmd(paths: list[Path]) -> None:
    """Run B0 on Python files and print findings against the original line numbers."""
    from slopdet.canon import format_source, line_map
    from slopdet.rules import run_rules

    found = 0
    for path in paths:
        original = path.read_text(encoding="utf-8")
        canon = format_source(original)
        if canon is None:
            typer.echo(f"{path}: cannot parse", err=True)
            continue
        mapping = line_map(original, canon)
        for s in run_rules(canon):
            start = mapping.get(s.start, s.start)
            typer.echo(f"{path}:{start}: {s.label} [{s.source}]")
            found += 1
    raise typer.Exit(1 if found else 0)


@app.command("export")
def export_cmd(
    ckpt: Path,
    out_dir: Path,
    threshold_file: Path = typer.Option(None, help="JSON from select-threshold"),
) -> None:
    """Write a self-contained serving directory (weights, threshold, tokenizer) for `serve`."""
    from slopdet.serve import export

    t = (
        None
        if threshold_file is None
        else float(json.loads(threshold_file.read_text())["threshold"])
    )
    out = export(ckpt, out_dir, t)
    typer.echo(f"exported {ckpt} to {out}")


@app.command("serve")
def serve_cmd(
    model_dir: Path,
    host: list[str] = typer.Option(["127.0.0.1"], help="address to listen on; repeatable"),
    port: int = 8765,
    threads: int = typer.Option(0, help="torch CPU threads; 0 keeps torch's default"),
) -> None:
    """Serve the tagger over HTTP for `slopdet scan` and the pre-commit hook."""
    from slopdet.serve import Scanner, serve

    scanner = Scanner(model_dir, threads=threads)
    serve(scanner, host, port)


@app.command("scan")
def scan_cmd(
    paths: list[str],
    url: str = typer.Option("", help="service address; default slopdet.url or 127.0.0.1:8765"),
) -> None:
    """Scan Python files or directories with the tagger, through the slopdet service."""
    from slopdet.client import scan_paths

    raise typer.Exit(scan_paths(paths, url or None))


@gold_app.command("sample")
def gold_sample(
    ai: Path = Path("data/real/judged/generated_test.jsonl"),
    human: Path = Path("data/real/judged/human_test.jsonl"),
    out: Path = Path("data/gold"),
    per_stratum: int = 500,
) -> None:
    """Make the ordered gold list once (seeded, interleaved across the three strata)."""
    from slopdet.gold import make_list, write_list
    from slopdet.schema import read_jsonl

    rows, code = make_list(read_jsonl(ai), read_jsonl(human), per_stratum)
    write_list(rows, code, out)
    typer.echo(f"wrote {len(rows)} files to {out}/gold_list.jsonl and gold_code.jsonl")


@gold_app.command("status")
def gold_status(gold_dir: Path = typer.Argument(Path("data/gold"))) -> None:
    """Progress per annotator: files done and skipped by stratum, and time per file."""
    import statistics

    from slopdet.gold import _load, read_labels

    rows = {r["id"]: r for r in _load(gold_dir / "gold_list.jsonl")}
    for path in sorted((gold_dir / "labels").glob("*.jsonl")):
        recs = read_labels(path)
        done = [r for r in recs.values() if r["status"] == "labeled"]
        by: dict[str, int] = {}
        for r in done:
            st = rows[r["id"]]["stratum"]
            by[st] = by.get(st, 0) + 1
        secs = [r["seconds"] for r in done if r["seconds"] > 0]
        med = statistics.median(secs) if secs else 0
        typer.echo(
            f"{path.stem}: {len(done)} labeled {by}, "
            f"{sum(r['status'] == 'skipped' for r in recs.values())} skipped, "
            f"median {med:.0f}s per file, {sum(secs) / 3600:.1f} h in all"
        )


@app.command("label")
def label_cmd(
    gold_dir: Path = typer.Argument(Path("data/gold")),
    host: list[str] = typer.Option(["127.0.0.1"], help="address to listen on; repeatable"),
    port: int = 8766,
) -> None:
    """Serve the gold-set labeling tool."""
    from slopdet.gold import LabelStore
    from slopdet.label_server import serve

    serve(LabelStore(gold_dir), host, port)


@app.command("show")
def show_cmd(
    samples: Path,
    label: str = typer.Option("", help="only spans with this label"),
    n: int = 5,
    seed: int = 0,
    context: int = 2,
) -> None:
    """Print random labeled spans with surrounding lines, for manual review."""
    import random

    from slopdet.schema import read_jsonl

    hits = [
        (s, sp) for s in read_jsonl(samples) for sp in s.spans if not label or sp.label == label
    ]
    typer.echo(f"{len(hits)} spans")
    for s, sp in random.Random(seed).sample(hits, min(n, len(hits))):
        lines = s.code.splitlines()
        lo, hi = max(1, sp.start - context), min(len(lines), sp.end + context)
        typer.echo(f"--- {s.id}  {sp.label} [{sp.source}] lines {sp.start}-{sp.end}")
        for i in range(lo, hi + 1):
            mark = ">" if sp.start <= i <= sp.end else " "
            typer.echo(f"{mark}{i:4d} {lines[i - 1]}")


def _labels(spec: str) -> list[str]:
    if spec == "judgment":
        return list(JUDGMENT)
    if spec == "all":
        return list(LABEL_IDS)
    return [x.strip() for x in spec.split(",") if x.strip()]


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    app()
