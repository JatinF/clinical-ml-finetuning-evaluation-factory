"""Structural checks and the measured adoption rule."""

import importlib.util

import numpy as np
import pytest
from fastapi.testclient import TestClient

from admin_factory.data import DATASET_ID, LABELS, ORIGINAL, SYNONYM, build_bundle
from admin_factory.decision import choose
from admin_factory.identity import KEL_TOKEN, VET_TOKEN
from admin_factory.models import ScoreRow
from admin_factory.registry import CANARY_BUCKETS, Registry, RegistryError
from admin_factory.service import Service
from admin_factory.study import run_study


def _row(name: str, indomain: float, drift: float) -> ScoreRow:
    return ScoreRow(
        name=name,
        indomain_precision=indomain,
        indomain_recall=indomain,
        indomain_f1=indomain,
        indomain_ece=0.0,
        drift_precision=drift,
        drift_recall=drift,
        drift_f1=drift,
        drift_ece=0.0,
        latency_seconds=0.0,
        cost_units=1,
    )


def test_catalog_is_administrative_and_drift_is_unseen() -> None:
    bundle = build_bundle()
    assert bundle.dataset_id == DATASET_ID
    assert (len(bundle.train.texts), len(bundle.indomain.texts), len(bundle.drift.texts)) == (
        600,
        200,
        200,
    )
    assert len(bundle.adapt.texts) == 40
    assert set(bundle.train.labels) == set(LABELS)
    train_blob = " ".join(bundle.train.texts)
    drift_blob = " ".join(bundle.drift.texts)
    for label in LABELS:
        for phrase in ORIGINAL[label]:
            assert phrase in train_blob
        for phrase in SYNONYM[label]:
            assert phrase not in train_blob
            assert phrase in drift_blob
    assert "SYN-PHI-" not in train_blob
    assert "SYN-PHI-" not in drift_blob


def test_adoption_rule_does_not_preset_a_winner() -> None:
    names = ("tfidf-logreg", "prompt-lexicon", "frozen-linear", "numpy-lora")
    adopt = choose(
        {name: _row(name, 0.70 if name != "numpy-lora" else 0.80, 0.70) for name in names}
    )
    assert adopt.adopt_finetune is True
    assert adopt.recommended == "numpy-lora"
    decline = choose(
        {name: _row(name, 0.90 if name != "numpy-lora" else 0.91, 0.40) for name in names}
    )
    assert decline.adopt_finetune is False
    assert decline.recommended == "tfidf-logreg"
    drift_rows = {}
    for name in names:
        indomain = 0.80 if name == "numpy-lora" else 0.70
        drift = 0.50 if name == "numpy-lora" else 0.60
        drift_rows[name] = _row(name, indomain, drift)
    drift_loss = choose(drift_rows)
    assert drift_loss.adopt_finetune is False


def test_lora_keeps_the_base_frozen_and_moves_the_adapter() -> None:
    study = run_study()
    assert study.frozen.still_frozen()
    assert study.adapter.adapter_moved()
    assert study.adapter.base is study.frozen
    assert set(study.rows) == {"tfidf-logreg", "prompt-lexicon", "frozen-linear", "numpy-lora"}
    for row in study.rows.values():
        assert 0.0 <= row.indomain_f1 <= 1.0
        assert 0.0 <= row.drift_f1 <= 1.0
        assert row.latency_seconds >= 0.0
        assert row.as_dict()["price"] == "none"
    again = choose(study.rows)
    assert again.recommended == study.decision.recommended
    assert again.adopt_finetune == study.decision.adopt_finetune
    from admin_factory.data import as_index

    truth = as_index(study.bundle.adapt.labels)
    frozen_pred = study.frozen.predict_proba(study.bundle.adapt.texts).argmax(axis=1)
    adapted_pred = study.adapter.predict_proba(study.bundle.adapt.texts).argmax(axis=1)
    frozen_acc = float(np.mean(frozen_pred == truth))
    adapted_acc = float(np.mean(adapted_pred == truth))
    assert adapted_acc > frozen_acc


def test_torch_and_peft_are_not_installed() -> None:
    assert importlib.util.find_spec("torch") is None
    assert importlib.util.find_spec("peft") is None
    assert importlib.util.find_spec("transformers") is None


def test_registry_rejects_regression_and_rolls_back() -> None:
    registry = Registry()
    assert registry.promote("weak", 0.2, stage="active", actor="SYN-USER-VET")["promoted"] is False
    shadow = registry.promote("weak", 0.2, stage="shadow", actor="SYN-USER-VET")
    assert shadow["promoted"] is True
    first = registry.promote("strong", 0.8, stage="active", actor="SYN-USER-VET")
    assert first["promoted"] is True
    blocked = registry.promote("weak", 0.2, stage="active", actor="SYN-USER-VET")
    assert blocked["promoted"] is False
    assert "regression" in blocked["reasons"]
    assert registry.active()["name"] == "strong"
    canary = registry.promote("peer", 0.81, stage="canary", actor="SYN-USER-VET")
    assert canary["promoted"] is True
    zero = next(
        case_id
        for case_id in (f"SYN-CASE-{index:04d}" for index in range(50))
        if __import__("zlib").crc32(case_id.encode("utf-8")) % CANARY_BUCKETS == 0
    )
    other = next(
        case_id
        for case_id in (f"SYN-CASE-{index:04d}" for index in range(50))
        if __import__("zlib").crc32(case_id.encode("utf-8")) % CANARY_BUCKETS != 0
    )
    assert registry.serve(zero) == "peer"
    assert registry.serve(other) == "strong"
    assert registry.promote("peer", 0.81, stage="active", actor="SYN-USER-VET")["promoted"] is True
    assert registry.rollback("SYN-USER-VET")["active"] == "strong"
    with pytest.raises(RegistryError):
        Registry().rollback("SYN-USER-VET")


def test_http_infer_promote_and_report() -> None:
    study = run_study()
    service = Service(study)
    from admin_factory.api import create_app

    client = TestClient(create_app(service))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["clinically_validated"] is False
    assert health.json()["coverage_decision"] is False
    assert health.json()["ehr_calls"] == 0
    denied = client.post(
        "/api/v1/registry/tfidf-logreg/promote",
        json={"stage": "active"},
    )
    assert denied.status_code == 401
    kel = client.post(
        "/api/v1/registry/tfidf-logreg/promote",
        headers={"Authorization": f"Bearer {KEL_TOKEN}"},
        json={"stage": "active"},
    )
    assert kel.status_code == 403
    promoted = client.post(
        f"/api/v1/registry/{study.decision.recommended}/promote",
        headers={"Authorization": f"Bearer {VET_TOKEN}"},
        json={"stage": "active"},
    )
    assert promoted.status_code == 200
    assert promoted.json()["promoted"] is True
    worst = min(study.rows.values(), key=lambda row: row.indomain_f1)
    recommended = study.rows[study.decision.recommended]
    if worst.name != recommended.name and worst.indomain_f1 < recommended.indomain_f1:
        rejected = client.post(
            f"/api/v1/registry/{worst.name}/promote",
            headers={"Authorization": f"Bearer {VET_TOKEN}"},
            json={"stage": "active"},
        )
        assert rejected.json()["promoted"] is False
    sample = study.bundle.indomain.texts[0]
    inferred = client.post("/api/v1/infer", json={"text": sample, "case_id": "SYN-CASE-0007"})
    assert inferred.status_code == 200
    body = inferred.json()
    assert body["label"] in LABELS
    assert body["notice"] == "ADMINISTRATIVE_ROUTE_DRAFT"
    assert body["coverage_decision"] is False
    assert "SYN-PHI-" not in inferred.text
    report = client.get("/api/v1/reports/models")
    assert report.json()["price"] == "none"
    assert report.json()["torch"] == "not-used"
    assert np.isfinite(study.rows["tfidf-logreg"].indomain_f1)


def test_benchmark_file_matches_the_adoption_rule() -> None:
    import json
    from pathlib import Path

    report = json.loads(Path("benchmarks/latest.json").read_text(encoding="utf-8"))
    rows = {
        item["name"]: _row(item["name"], item["indomain_f1"], item["drift_f1"])
        for item in report["models"]
    }
    decision = choose(rows)
    assert decision.recommended == report["decision"]["recommended"]
    assert decision.adopt_finetune is report["decision"]["adopt_finetune"]
    assert report["price"] == "none"
    assert report["torch"] == "not-used"


def test_mlflow_sqlite_log(tmp_path: object) -> None:
    import mlflow

    study = run_study()
    assert hasattr(tmp_path, "__truediv__")
    uri = f"sqlite:///{tmp_path}/mlflow.db"  # type: ignore[operator]
    mlflow.set_tracking_uri(uri)
    Service(study, tracking_uri=uri)
    frame = mlflow.search_runs(max_results=10)
    assert len(frame) == 4
