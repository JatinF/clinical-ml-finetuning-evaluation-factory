"""Inference over the study, with a gated registry."""

from typing import Any

from admin_factory.data import LABELS, NOTICE
from admin_factory.identity import Actor, require_scope
from admin_factory.registry import Registry
from admin_factory.study import Study, run_study


class Service:
    def __init__(self, study: Study | None = None, tracking_uri: str | None = None) -> None:
        self.study = study or run_study()
        self.registry = Registry()
        self.tracking_uri = tracking_uri
        self.ehr_calls = 0
        if tracking_uri is not None:
            self._log_mlflow()

    def infer(self, text: str, case_id: str) -> dict[str, Any]:
        name = self.registry.serve(case_id)
        model = self.study.models[name]
        probabilities = model.predict_proba([text])[0]
        index = int(probabilities.argmax())
        label = LABELS[index]
        return {
            "case_id": case_id,
            "model_id": name,
            "label": label,
            "confidence": float(probabilities[index]),
            "notice": NOTICE,
            "coverage_decision": False,
            "ehr_calls": self.ehr_calls,
        }

    def promote(self, name: str, actor: Actor, *, stage: str) -> dict[str, Any]:
        require_scope(actor, "registry.promote")
        row = self.study.rows.get(name)
        if row is None:
            from admin_factory.registry import RegistryError

            raise RegistryError("unknown_model", "model is not in the study", 404)
        return self.registry.promote(name, row.indomain_f1, stage=stage, actor=actor.user_id)

    def rollback(self, actor: Actor) -> dict[str, Any]:
        require_scope(actor, "registry.promote")
        return self.registry.rollback(actor.user_id)

    def report(self) -> dict[str, object]:
        return self.study.as_dict()

    def _log_mlflow(self) -> None:
        import mlflow

        if self.tracking_uri is None:
            return
        mlflow.set_tracking_uri(self.tracking_uri)
        for row in self.study.rows.values():
            with mlflow.start_run(run_name=row.name):
                mlflow.log_param("dataset_id", self.study.bundle.dataset_id)
                mlflow.log_metric("indomain_f1", row.indomain_f1)
                mlflow.log_metric("drift_f1", row.drift_f1)
                mlflow.log_metric("latency_seconds", row.latency_seconds)
