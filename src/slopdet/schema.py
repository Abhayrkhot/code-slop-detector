"""Sample and span records, stored as JSON Lines.

A span covers 1-based inclusive line numbers of `Sample.code` (the canonical, formatted source).
"""

from __future__ import annotations

import gzip
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson

from slopdet.labels import check


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    label: str
    score: float = 1.0
    source: str = ""

    def __post_init__(self) -> None:
        check(self.label)
        if self.start < 1 or self.end < self.start:
            raise ValueError(f"bad span {self.start}-{self.end}")

    def lines(self) -> range:
        return range(self.start, self.end + 1)

    def overlaps(self, other: Span) -> bool:
        return self.start <= other.end and other.start <= self.end

    def to_json(self) -> dict[str, Any]:
        d: dict[str, Any] = {"start": self.start, "end": self.end, "label": self.label}
        if self.score != 1.0:
            d["score"] = round(self.score, 6)
        if self.source:
            d["source"] = self.source
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Span:
        return cls(
            int(d["start"]),
            int(d["end"]),
            d["label"],
            float(d.get("score", 1.0)),
            d.get("source", ""),
        )


@dataclass
class Sample:
    id: str
    code: str
    spans: list[Span] = field(default_factory=list)
    split: str = ""
    origin: str = ""  # human | injected | generated
    meta: dict[str, Any] = field(default_factory=dict)

    def n_lines(self) -> int:
        return self.code.count("\n") + (0 if self.code.endswith("\n") or not self.code else 1)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "code": self.code,
            "spans": [s.to_json() for s in sorted(self.spans)],
            "split": self.split,
            "origin": self.origin,
            "meta": self.meta,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Sample:
        return cls(
            id=d["id"],
            code=d["code"],
            spans=[Span.from_json(s) for s in d.get("spans", [])],
            split=d.get("split", ""),
            origin=d.get("origin", ""),
            meta=d.get("meta", {}),
        )


def read_jsonl(path: str | Path) -> Iterator[Sample]:
    """Samples from a JSONL file, gzipped when the name ends in .gz."""
    with gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield Sample.from_json(orjson.loads(line))


def write_jsonl(path: str | Path, samples: Iterable[Sample]) -> int:
    n = 0
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "wb") as f:
        for s in samples:
            f.write(orjson.dumps(s.to_json()))
            f.write(b"\n")
            n += 1
    tmp.replace(p)
    return n
