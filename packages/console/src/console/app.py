"""Operator console (F16): case view, runs, registry, diffs, metrics, approve / reject / roll back,
and the live 3D view (``console.live``).

Reads the control plane and the public case data; it never opens labels. Every
state-changing action requires HTTP Basic credentials: the username is recorded as
the approver in the audit log, and the password must equal ``RECON_CONSOLE_TOKEN``.
With no token configured, mutating actions are disabled. Cross-site form posts are
refused. v1 binds to localhost; behind SSO on AWS the identity comes from the proxy.
"""

import difflib
import hmac
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates

from console.live import register_live
from controlplane.registry import RegistryError, VersionView
from evolve.config import Settings, load_settings
from evolve.models import ConfigError, load_taskpack
from evolve.services import ControlPlane, open_controlplane, open_services

log = logging.getLogger(__name__)

TOKEN_ENV = "RECON_CONSOLE_TOKEN"  # noqa: S105 - name of an environment variable, not a secret
TEMPLATES = Jinja2Templates(directory=str(Path(__file__).with_name("templates")))
Resume = Callable[[Settings, str], None]


def resume_in_background(settings: Settings, run_id: str) -> None:
    """Continue an evolution run after a decision, off the request thread."""

    def work() -> None:
        from evolve.orchestrator import EvolutionOrchestrator

        try:
            with open_services(settings) as services:
                orchestrator = EvolutionOrchestrator(services)
                try:
                    orchestrator.resume(run_id)
                finally:
                    orchestrator.close()
        except Exception as exc:
            log.exception("resuming run %s failed", run_id)
            open_controlplane(settings).registry.log_run_event(
                run_id, "resume_failed", {"error": type(exc).__name__, "hint": f"run `recon evolve resume {run_id}`"}, "console"
            )

    threading.Thread(target=work, name=f"resume-{run_id}", daemon=False).start()


def _metric_rows(versions: list[VersionView]) -> list[dict[str, Any]]:
    rows = []
    for view in versions:
        for key, stats in sorted(view.scores.items()):
            split, _, model = key.partition("@")
            rows.append(
                {
                    "version": view.version_id, "status": view.status, "default": view.is_default, "split": split,
                    "model": model, "accuracy": stats["pass_rate"], "accuracy_spread": stats["pass_rate_spread"],
                    "force_match": stats["force_match_rate"], "tokens_per_solved": stats["tokens_per_solved"],
                    "tokens_per_case": stats["tokens_per_case"], "seeds": stats["n_seeds"],
                }
            )  # fmt: skip
    return rows


def create_app(settings: Settings | None = None, resume: Resume = resume_in_background) -> FastAPI:
    settings = settings or load_settings()
    plane: ControlPlane = open_controlplane(settings)
    app = FastAPI(title="Recon Agent console", docs_url=None, redoc_url=None, openapi_url=None)
    basic = HTTPBasic(auto_error=False)
    register_live(app, plane, settings)

    def operator(request: Request, credentials: Annotated[HTTPBasicCredentials | None, Depends(basic)]) -> str:
        token = os.environ.get(TOKEN_ENV, "")
        if not token:
            raise HTTPException(403, f"mutating actions are disabled: set {TOKEN_ENV} to enable them")
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "cross-site requests are not allowed")
        if request.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
            raise HTTPException(403, "cross-site requests are not allowed")
        if (
            credentials is None
            or not credentials.username.strip()
            or not hmac.compare_digest(credentials.password.encode(), token.encode())
        ):
            raise HTTPException(401, "operator credentials required", headers={"WWW-Authenticate": 'Basic realm="recon console"'})
        return f"console:{credentials.username.strip()[:64]}"

    def page(request: Request, name: str, **context: Any) -> HTMLResponse:
        context.setdefault("default_version", plane.registry.default_version())
        context["mutations_enabled"] = bool(os.environ.get(TOKEN_ENV))
        return TEMPLATES.TemplateResponse(request, name, context)

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"status": "ok", "default_version": plane.registry.default_version()}

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request) -> HTMLResponse:
        versions = plane.registry.versions()
        rows = _metric_rows(versions)
        top = max((r["tokens_per_solved"] or 0 for r in rows), default=0) or 1
        return page(request, "dashboard.html", rows=rows, max_tokens=top, pending=plane.registry.pending_approvals(),
                    chains={"traces": plane.traces.verify(), "registry": plane.registry.verify()})  # fmt: skip

    @app.get("/cases", response_class=HTMLResponse)
    def cases(request: Request, version: str | None = None, split: str | None = None, failed: bool = False) -> HTMLResponse:
        records = plane.traces.query(
            harness_version=version or None, split=split or None, passed=0 if failed else None, newest_first=True, limit=300
        )
        return page(request, "cases.html", records=records, version=version or "", split=split or "", failed=failed)

    @app.get("/cases/{seq}", response_class=HTMLResponse)
    def case_view(request: Request, seq: int) -> HTMLResponse:
        record = plane.traces.get(seq)
        if record is None:
            raise HTTPException(404, "rollout not found")
        try:
            exception = load_taskpack(settings).get_case(record.case_id).payload
        except ConfigError, KeyError:
            exception = {"case_id": record.case_id}
        return page(request, "case.html", record=record, exception=exception)

    @app.get("/runs", response_class=HTMLResponse)
    def runs(request: Request) -> HTMLResponse:
        summaries = []
        for run_id in reversed(plane.registry.run_ids()):
            events = plane.registry.run_events(run_id)
            summaries.append({"run_id": run_id, "started": events[0]["ts"], "last": events[-1]["stage"], "events": len(events)})
        return page(request, "runs.html", runs=summaries)

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_view(request: Request, run_id: str) -> HTMLResponse:
        events = plane.registry.run_events(run_id)
        if not events:
            raise HTTPException(404, "run not found")
        rounds: dict[int, list[dict[str, Any]]] = {}
        for event in events:
            rounds.setdefault(int(event.get("round", 0)), []).append(event)
        pending = [a for a in plane.registry.pending_approvals() if a.run_id == run_id]
        return page(request, "run.html", run_id=run_id, rounds=rounds, pending=pending)

    @app.get("/registry", response_class=HTMLResponse)
    def registry(request: Request) -> HTMLResponse:
        return page(request, "registry.html", versions=plane.registry.versions())

    @app.get("/registry/export")
    def export() -> JSONResponse:
        return JSONResponse(plane.registry.export())

    @app.get("/registry/{version_id}", response_class=HTMLResponse)
    def version_view(request: Request, version_id: str) -> HTMLResponse:
        view = plane.registry.get_version(version_id)
        if view is None:
            raise HTTPException(404, "version not found")
        return page(request, "version.html", view=view, lineage=plane.registry.lineage(version_id))

    @app.get("/diff", response_class=HTMLResponse)
    def diff(request: Request, a: str, b: str) -> HTMLResponse:
        try:
            left, right = plane.harnesses.get(a), plane.harnesses.get(b)
        except KeyError as exc:
            raise HTTPException(404, "version not found") from exc
        files = {
            name: "\n".join(
                difflib.unified_diff(
                    left.sources[name].splitlines(), right.sources[name].splitlines(), f"{a}/{name}", f"{b}/{name}", lineterm=""
                )
            )
            for name in sorted(left.sources)
        }
        return page(request, "diff.html", a=a, b=b, files=files)

    @app.post("/approvals/{run_id}/{version_id}")
    def decide(
        run_id: str,
        version_id: str,
        actor: Annotated[str, Depends(operator)],
        decision: Annotated[str, Form()],
        comment: Annotated[str, Form()] = "",
    ) -> RedirectResponse:
        if decision not in ("approve", "reject"):
            raise HTTPException(400, "decision must be approve or reject")
        try:
            plane.registry.decide_approval(run_id, version_id, decision, actor, comment[:500])  # type: ignore[arg-type]
        except RegistryError as exc:
            raise HTTPException(409, str(exc)) from exc
        resume(settings, run_id)
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/registry/{version_id}/rollback")
    def rollback(
        version_id: str, actor: Annotated[str, Depends(operator)], reason: Annotated[str, Form()] = "operator rollback"
    ) -> RedirectResponse:
        try:
            plane.registry.rollback(version_id, actor, reason[:500])
        except RegistryError as exc:
            raise HTTPException(409, str(exc)) from exc
        return RedirectResponse("/registry", status_code=303)

    return app
