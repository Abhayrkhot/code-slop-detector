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
) -> None:
    """Write one teacher request per (file, function, label) choice."""
    import gzip

    from slopdet.inject.pipeline import build_requests

    counts = build_requests(corpus, out, seed)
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
    requests: Path = Path("data/inject/requests.jsonl.gz"),
    responses: Path = Path("data/inject/responses.jsonl"),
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
