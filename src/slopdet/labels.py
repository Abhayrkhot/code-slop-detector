"""The slop taxonomy (see docs/taxonomy.md). Label ids are stable; never rename one."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["judgment", "mechanical"]


@dataclass(frozen=True)
class Label:
    id: str
    kind: Kind
    summary: str
    model_target: bool = True


LABELS: tuple[Label, ...] = (
    Label("restating-comment", "judgment", "comment or docstring that only narrates the code"),
    Label("needless-abstraction", "judgment", "indirection that adds no behavior"),
    Label("defensive-redundancy", "judgment", "check that cannot fail or repeats validation"),
    Label("silent-fallback", "judgment", "broad except or default that hides failure"),
    Label("hollow-test", "judgment", "test that cannot catch a regression"),
    Label("reinvented-stdlib", "judgment", "hand-written copy of a builtin or stdlib function"),
    Label("verbose-logic", "judgment", "roundabout code for something simple"),
    Label("log-noise", "judgment", "logging or printing that narrates or decorates"),
    Label("dead-code", "mechanical", "unused, unreachable or commented-out code"),
    Label("placeholder", "mechanical", "stub, TODO or deferred code left in"),
    Label(
        "hallucinated-import",
        "mechanical",
        "import of a module or name that does not exist",
        model_target=False,
    ),
)

BY_ID: dict[str, Label] = {lab.id: lab for lab in LABELS}
LABEL_IDS: tuple[str, ...] = tuple(lab.id for lab in LABELS)
JUDGMENT: tuple[str, ...] = tuple(lab.id for lab in LABELS if lab.kind == "judgment")
MECHANICAL: tuple[str, ...] = tuple(lab.id for lab in LABELS if lab.kind == "mechanical")
MODEL_TARGETS: tuple[str, ...] = tuple(lab.id for lab in LABELS if lab.model_target)


def check(label: str) -> str:
    if label not in BY_ID:
        raise ValueError(f"unknown label {label!r}; known: {', '.join(LABEL_IDS)}")
    return label
