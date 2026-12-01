"""Operator console: views, authentication and the approve / reject / roll back actions."""

import base64

import pytest
from fastapi.testclient import TestClient

from console.app import TOKEN_ENV, create_app
from evolve.orchestrator import EvolutionOrchestrator
from evolve.services import open_services


def _auth(user: str = "test-approver", password: str = "console-test-token") -> dict[str, str]:
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()}


@pytest.fixture
def paused_run(settings):
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-console")
        orchestrator.close()
        return settings, services.registry.default_version(), outcome.pending["version"]


def test_pages_render_and_show_case_resolution_and_verdict_side_by_side(paused_run):
    settings, seed, candidate = paused_run
    client = TestClient(create_app(settings, resume=lambda s, run_id: None))
    assert client.get("/healthz").json() == {"status": "ok", "default_version": seed}
    dashboard = client.get("/").text
    assert "waiting for approval" in dashboard
    assert "intact" in dashboard
    assert seed in dashboard
    cases = client.get("/cases", params={"version": seed, "split": "validation", "failed": "true"})
    assert cases.status_code == 200
    assert "no_submission" in cases.text
    submitted = next(r for r in open_services_traces(settings) if r.submission)
    case = client.get(f"/cases/{submitted.seq}").text
    for heading in ("Exception", "Proposed resolution", "Verifier result", "Evidence", "Trajectory", "observed_variance_minor"):
        assert heading in case
    run = client.get("/runs/run-console").text
    assert "diagnosed" in run
    assert "harness_fault" in run
    assert "gate passed" in run
    assert "MAX_NUDGES" in run
    assert "run-console" in client.get("/runs").text
    registry = client.get("/registry").text
    assert seed in registry
    assert candidate in registry
    version = client.get(f"/registry/{candidate}").text
    assert "changed_lines_executed" in version
    assert "Audit history" in version
    assert "Diagnosis" in version
    diff = client.get("/diff", params={"a": seed, "b": candidate}).text
    assert "MAX_NUDGES" in diff
    assert "identical" in diff
    assert client.get("/registry/export").json()["chain"]["ok"]
    for missing in ("/cases/999999", "/runs/nope", "/registry/hnope", "/diff?a=hnope&b=hnope"):
        assert client.get(missing).status_code == 404
    assert "<script>" not in client.get("/cases", params={"version": "<script>alert(1)</script>"}).text


def open_services_traces(settings):
    from evolve.services import open_controlplane

    return open_controlplane(settings).traces.query(limit=200)


def test_mutations_need_a_configured_token_and_valid_same_site_credentials(paused_run, monkeypatch: pytest.MonkeyPatch):
    settings, seed, candidate = paused_run
    resumed: list[str] = []
    client = TestClient(create_app(settings, resume=lambda s, run_id: resumed.append(run_id)), follow_redirects=False)
    url = f"/approvals/run-console/{candidate}"
    assert client.post(url, data={"decision": "approve"}, headers=_auth()).status_code == 403, "disabled without a token"
    monkeypatch.setenv(TOKEN_ENV, "console-test-token")
    assert client.post(url, data={"decision": "approve"}).status_code == 401
    assert client.post(url, data={"decision": "approve"}, headers=_auth(password="wrong")).status_code == 401
    assert client.post(url, data={"decision": "approve"}, headers={**_auth(), "Origin": "https://evil.example"}).status_code == 403
    assert client.post(url, data={"decision": "approve"}, headers={**_auth(), "Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.post(url, data={"decision": "maybe"}, headers=_auth()).status_code == 400
    assert resumed == []
    assert "Approve and promote" in client.get("/runs/run-console").text

    assert client.post(url, data={"decision": "approve", "comment": "ok"}, headers=_auth()).status_code == 303
    assert resumed == ["run-console"]
    assert client.post(url, data={"decision": "reject"}, headers=_auth()).status_code == 409, "a decision cannot be changed"
    with open_services(settings) as services:
        approval = services.registry.approval("run-console", candidate)
        assert approval.decision == "approve"
        assert approval.approver == "console:test-approver"
        orchestrator = EvolutionOrchestrator(services)
        orchestrator.resume("run-console")
        orchestrator.close()
        assert services.registry.get_version(candidate).status == "promoted"

    assert client.post(f"/registry/{seed}/rollback", data={"reason": "drill"}).status_code == 401
    assert client.post(f"/registry/{seed}/rollback", data={"reason": "drill"}, headers=_auth()).status_code == 303
    assert client.get("/healthz").json()["default_version"] == seed
    assert client.post(f"/registry/{seed}/rollback", headers=_auth()).status_code == 409
    audit = client.get("/registry/export").json()["audit_log"]
    assert audit[-1]["kind"] == "rolled_back"
    assert audit[-1]["actor"] == "console:test-approver"
