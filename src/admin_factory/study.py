"""Train the four approaches and score in-domain plus drifted notes."""

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from admin_factory.data import LABELS, Bundle, as_index, build_bundle
from admin_factory.decision import Decision, choose
from admin_factory.metrics import expected_calibration_error, macro_scores
from admin_factory.models import (
    ClassicalModel,
    FrozenLinear,
    LexiconModel,
    LoraAdapter,
    ScoreRow,
    fit_all,
)


class Predictor(Protocol):
    name: str
    cost_units: int

    def predict_proba(self, texts: tuple[str, ...] | list[str]) -> NDArray[np.float64]: ...


@dataclass
class Study:
    bundle: Bundle
    models: dict[str, Predictor]
    rows: dict[str, ScoreRow]
    decision: Decision
    frozen: FrozenLinear
    adapter: LoraAdapter

    def as_dict(self) -> dict[str, object]:
        return {
            "dataset_id": self.bundle.dataset_id,
            "seed": self.bundle.seed,
            "task": "administrative-route",
            "labels": list(LABELS),
            "counts": {
                "train": len(self.bundle.train.texts),
                "indomain": len(self.bundle.indomain.texts),
                "drift": len(self.bundle.drift.texts),
                "adapt": len(self.bundle.adapt.texts),
            },
            "models": [row.as_dict() for row in self.rows.values()],
            "decision": self.decision.as_dict(),
            "price": "none",
            "torch": "not-used",
            "peft": "not-used",
            "notice": "ADMINISTRATIVE_ROUTE_DRAFT",
        }


def _score(model: Predictor, texts: tuple[str, ...], labels: tuple[str, ...]) -> tuple[
    float, float, float, float, float
]:
    started = time.perf_counter()
    probabilities = model.predict_proba(texts)
    elapsed = time.perf_counter() - started
    predicted = probabilities.argmax(axis=1).astype(np.int64)
    truth = as_index(labels)
    precision, recall, f1 = macro_scores(truth, predicted, len(LABELS))
    ece = expected_calibration_error(probabilities, truth)
    return precision, recall, f1, ece, elapsed


def run_study(bundle: Bundle | None = None) -> Study:
    data = bundle or build_bundle()
    classical, lexicon, frozen, adapter = fit_all(data)
    models: dict[str, Predictor] = {
        classical.name: classical,
        lexicon.name: lexicon,
        frozen.name: frozen,
        adapter.name: adapter,
    }
    rows: dict[str, ScoreRow] = {}
    for model in models.values():
        in_p, in_r, in_f, in_e, latency = _score(model, data.indomain.texts, data.indomain.labels)
        drift_p, drift_r, drift_f, drift_e, _drift_latency = _score(
            model, data.drift.texts, data.drift.labels
        )
        rows[model.name] = ScoreRow(
            name=model.name,
            indomain_precision=in_p,
            indomain_recall=in_r,
            indomain_f1=in_f,
            indomain_ece=in_e,
            drift_precision=drift_p,
            drift_recall=drift_r,
            drift_f1=drift_f,
            drift_ece=drift_e,
            latency_seconds=latency,
            cost_units=model.cost_units,
        )
    return Study(
        bundle=data,
        models=models,
        rows=rows,
        decision=choose(rows),
        frozen=frozen,
        adapter=adapter,
    )


def model_names() -> tuple[str, ...]:
    return (ClassicalModel.name, LexiconModel.name, FrozenLinear.name, LoraAdapter.name)
