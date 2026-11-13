"""Deterministic synthetic notes for an administrative routing task.

The labels are clerk-routing buckets. They are not diagnoses, coverage
decisions, or treatment choices. Seed 11. No patient records.
"""

from dataclasses import dataclass

import numpy as np

SEED = 11
DATASET_ID = "SYN-DS-ADMIN-001"
TENANT = "SYN-TENANT-LEDGERADMIN"
TASK = "SYN-TASK-ADMIN-ROUTE"
NOTICE = "ADMINISTRATIVE_ROUTE_DRAFT"

LABELS: tuple[str, ...] = (
    "missing_attachment",
    "inactive_coverage",
    "duplicate_submission",
    "ready_for_review",
)

ORIGINAL: dict[str, tuple[str, ...]] = {
    "missing_attachment": ("attachment absent", "document not attached", "missing form"),
    "inactive_coverage": ("coverage inactive", "plan termed", "eligibility ended"),
    "duplicate_submission": ("duplicate claim", "already submitted", "repeat filing"),
    "ready_for_review": ("packet complete", "ready for review", "documents attached"),
}

SYNONYM: dict[str, tuple[str, ...]] = {
    "missing_attachment": ("file omitted", "enclosure lacking", "form left out"),
    "inactive_coverage": ("benefit lapsed", "membership ended", "policy dormant"),
    "duplicate_submission": ("second filing", "claim repeated", "resubmitted packet"),
    "ready_for_review": ("queue for clerk", "packet finished", "review ready"),
}


@dataclass(frozen=True)
class Split:
    name: str
    texts: tuple[str, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Bundle:
    dataset_id: str
    seed: int
    train: Split
    indomain: Split
    drift: Split
    adapt: Split


def _note(phrase: str, index: int) -> str:
    return f"{phrase} ledger ref {index:04d} tenant packet"


def _rows(
    rng: np.random.Generator,
    phrases: dict[str, tuple[str, ...]],
    count: int,
    start: int,
    *,
    noise: float,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    texts: list[str] = []
    labels: list[str] = []
    for offset in range(count):
        label = LABELS[offset % len(LABELS)]
        if noise > 0 and float(rng.random()) < noise:
            label = LABELS[int(rng.integers(0, len(LABELS)))]
        choices = phrases[label]
        phrase = choices[offset % len(choices)]
        texts.append(_note(phrase, start + offset))
        labels.append(label)
    return tuple(texts), tuple(labels)


def build_bundle() -> Bundle:
    rng = np.random.default_rng(SEED)
    train_x, train_y = _rows(rng, ORIGINAL, 600, 0, noise=0.04)
    in_x, in_y = _rows(rng, ORIGINAL, 200, 1000, noise=0.0)
    drift_x, drift_y = _rows(rng, SYNONYM, 200, 2000, noise=0.0)
    adapt_x, adapt_y = _rows(rng, SYNONYM, 40, 3000, noise=0.0)
    return Bundle(
        dataset_id=DATASET_ID,
        seed=SEED,
        train=Split("train", train_x, train_y),
        indomain=Split("indomain", in_x, in_y),
        drift=Split("drift", drift_x, drift_y),
        adapt=Split("adapt", adapt_x, adapt_y),
    )


def label_index(label: str) -> int:
    return LABELS.index(label)


def as_index(labels: tuple[str, ...]) -> np.ndarray:
    return np.asarray([label_index(label) for label in labels], dtype=np.int64)
