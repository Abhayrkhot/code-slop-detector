"""Run teacher requests through vLLM offline (Explorer GPU job). Standard library + vLLM only.

Resumable: ids already in the output file are skipped, so an 8-hour job that times out can be
resubmitted with the same arguments. Requests are grouped by max_tokens so each vLLM call uses
one SamplingParams.

    python3 scripts/run_teacher.py --requests req.jsonl.gz --out resp.jsonl \
        --model Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 [--shard 0 --num-shards 2]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import zlib
from collections import defaultdict
from pathlib import Path


def read_requests(path: str, shard: int, num_shards: int) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    out = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if zlib.crc32(r["id"].encode()) % num_shards == shard:
                out.append(r)
    return out


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue  # a line cut off when the previous job was killed
    return ids


def bucket(max_tokens: int) -> int:
    for b in (512, 1024, 2048, 3072):
        if max_tokens <= b:
            return b
    return 3072


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-mode", default="auto", help="'mistral' for Mistral models")
    ap.add_argument("--config-format", default="auto")
    ap.add_argument("--load-format", default="auto")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    reqs = read_requests(args.requests, args.shard, args.num_shards)
    done = done_ids(out)
    todo = [r for r in reqs if r["id"] not in done]
    print(
        f"shard {args.shard}/{args.num_shards}: {len(reqs)} requests, {len(done)} done, {len(todo)} to run",
        flush=True,
    )
    if not todo:
        return
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        seed=args.seed,
        tokenizer_mode=args.tokenizer_mode,
        config_format=args.config_format,
        load_format=args.load_format,
    )
    meta = {
        "model": args.model,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "job": os.environ.get("SLURM_JOB_ID", ""),
    }
    groups: dict[int, list[dict]] = defaultdict(list)
    for r in todo:
        groups[bucket(int(r["max_tokens"]))].append(r)
    t0 = time.time()
    n_tok = n_req = 0
    with open(out, "a", encoding="utf-8") as f:
        for max_tokens, rows in sorted(groups.items()):
            params = SamplingParams(
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=max_tokens,
                seed=args.seed,
            )
            for i in range(0, len(rows), args.chunk):
                chunk = rows[i : i + args.chunk]
                results = llm.chat([r["messages"] for r in chunk], params, use_tqdm=False)
                for r, res in zip(chunk, results, strict=True):
                    o = res.outputs[0]
                    n_tok += len(o.token_ids)
                    f.write(
                        json.dumps(
                            {
                                "id": r["id"],
                                "text": o.text,
                                "finish_reason": o.finish_reason,
                                "out_tokens": len(o.token_ids),
                                **meta,
                            }
                        )
                        + "\n"
                    )
                f.flush()
                n_req += len(chunk)
                dt = time.time() - t0
                print(
                    f"{n_req}/{len(todo)} done, {n_tok / dt:.0f} out tok/s, {n_req / dt:.1f} req/s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
