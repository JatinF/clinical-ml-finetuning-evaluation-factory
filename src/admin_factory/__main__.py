"""Console entry points."""

import json
import sys
from pathlib import Path

import uvicorn

from admin_factory.api import create_app
from admin_factory.identity import VET_TOKEN, Actor, require_actor
from admin_factory.service import Service
from admin_factory.study import run_study


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if command == "serve":
        uvicorn.run(create_app(), host="127.0.0.1", port=8000)
        return
    if command == "train":
        study = run_study()
        target = Path("benchmarks") / "comparison.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(study.as_dict(), indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(study.decision.as_dict(), indent=2) + "\n")
        return
    if command == "demo":
        service = Service()
        service.promote(
            service.study.decision.recommended,
            _promoter(),
            stage="active",
        )
        sample = service.study.bundle.indomain.texts[0]
        result = service.infer(sample, "SYN-CASE-0001")
        lines = [
            "Administrative routing study",
            "----------------------------",
            f"Dataset: {service.study.bundle.dataset_id}",
            f"Recommended: {service.study.decision.recommended}",
            f"Adopt fine-tune: {service.study.decision.adopt_finetune}",
            f"Sample label: {result['label']}",
            f"Notice: {result['notice']}",
            "Coverage decision: false",
            "EHR calls: 0",
            "",
        ]
        sys.stdout.write("\n".join(lines))
        return
    raise SystemExit(f"unknown command {command}")


def _promoter() -> Actor:
    return require_actor(VET_TOKEN)


if __name__ == "__main__":
    main()
