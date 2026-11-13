"""HTTP inference. The response is an administrative draft."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from admin_factory import __version__
from admin_factory.identity import require_actor
from admin_factory.registry import RegistryError
from admin_factory.service import Service


class InferBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    case_id: str


class StageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str


def create_app(service: Service | None = None) -> FastAPI:
    app = FastAPI(
        title="Clinical ML Training Evaluation Factory",
        version=__version__,
        description=(
            "Synthetic administrative routing comparison. "
            "Not a coverage decision and not a clinical system."
        ),
    )
    app.state.service = service or Service()

    @app.exception_handler(RegistryError)
    def on_error(_request: Request, exc: RegistryError) -> JSONResponse:
        return JSONResponse(
            {"error": exc.code, "message": exc.message}, status_code=exc.status_code
        )

    def current() -> Service:
        runtime = app.state.service
        if not isinstance(runtime, Service):
            raise RuntimeError("service missing")
        return runtime

    def actor_from(request: Request) -> Any:
        header = request.headers.get("authorization")
        token = None
        if header is not None and header.lower().startswith("bearer "):
            token = header.split(" ", 1)[1]
        return require_actor(token)

    @app.get("/health")
    def health() -> dict[str, Any]:
        runtime = current()
        body = runtime.report()
        decision = body["decision"]
        recommended = decision["recommended"] if isinstance(decision, dict) else None
        return {
            "status": "ok",
            "simulation": True,
            "clinically_validated": False,
            "coverage_decision": False,
            "version": __version__,
            "dataset_id": body["dataset_id"],
            "recommended": recommended,
            "ehr_calls": runtime.ehr_calls,
            "torch": "not-used",
        }

    @app.get("/api/v1/reports/models")
    def report() -> dict[str, object]:
        return current().report()

    @app.post("/api/v1/infer")
    def infer(body: InferBody) -> dict[str, Any]:
        return current().infer(body.text, body.case_id)

    @app.post("/api/v1/registry/{model_id}/promote")
    def promote(model_id: str, body: StageBody, request: Request) -> dict[str, Any]:
        return current().promote(model_id, actor_from(request), stage=body.stage)

    @app.post("/api/v1/registry/rollback")
    def rollback(request: Request) -> dict[str, Any]:
        return current().rollback(actor_from(request))

    return app
