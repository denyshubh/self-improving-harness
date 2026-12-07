"""Live 3D view: the OTLP/HTTP receiver, the JSON the scene reads, and the ``--live`` wiring."""

import gzip
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from console.app import create_app
from console.live import SPAN_CAPACITY, STATIC_DIR, SpanHub, compact_event, span_kind
from controlplane.chain import ChainedTable
from evolve.cli import main
from evolve.orchestrator import EvolutionOrchestrator
from evolve.services import open_services
from harness_core import telemetry

PROTOBUF = {"Content-Type": "application/x-protobuf"}


@pytest.fixture
def exported() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def live_run(settings, exported):
    """One offline evolution run, with every span it emitted captured for the receiver."""
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-live")
        orchestrator.close()
    client = TestClient(create_app(settings, resume=lambda s, run_id: None))
    return client, outcome, list(exported.get_finished_spans())


def test_receiver_takes_real_run_spans_over_otlp_and_serves_them_by_cursor(live_run):
    client, _, spans = live_run
    assert client.get("/live/poll").json()["cursor"] == 0, "a page that just opened starts from now"
    body = encode_spans(spans).SerializeToString()
    response = client.post("/v1/traces", content=body, headers=PROTOBUF)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-protobuf"
    assert response.content == ExportTraceServiceResponse().SerializeToString()

    poll = client.get("/live/poll", params={"cursor": 0}).json()
    assert poll["telemetry"]["spans"] == len(spans)
    assert poll["telemetry"]["posts"]["traces"] == 1
    assert set(poll["heads"]) == {"registry", "traces"}
    received = []
    cursor = 0
    while True:
        page = client.get("/live/poll", params={"cursor": cursor}).json()
        if not page["spans"]:
            break
        received += page["spans"]
        cursor = page["cursor"]
    assert len(received) == min(len(spans), SPAN_CAPACITY), "the ring keeps the newest spans"
    assert [s["id"] for s in received] == sorted(s["id"] for s in received)
    kinds = {s["kind"] for s in received}
    assert {"chat", "tool", "agent", "stage", "batch", "gate"} <= kinds

    by_span = {s["span"]: s for s in received}
    chat = next(s for s in received if s["kind"] == "chat" and "harness.case.id" in s["attrs"])
    episode = by_span[chat["parent"]]
    assert episode["kind"] == "agent", "a task agent's model calls are children of its episode span"
    assert episode["attrs"]["harness.case.id"] == chat["attrs"]["harness.case.id"]
    assert chat["end"] >= chat["start"] > 0
    stages = {s["attrs"]["harness.evolve.stage"] for s in received if s["kind"] == "stage"}
    assert {"evaluate", "diagnose", "propose", "validate"} <= stages
    for span in received:
        assert all(key.startswith(("gen_ai.", "harness.", "error.")) for key in span["attrs"])

    assert client.get("/live/poll", params={"cursor": cursor}).json()["spans"] == []
    assert client.get("/live/poll", params={"cursor": 10**9}).json()["spans"] == [], "a cursor from before a restart resets"


def test_receiver_accepts_gzip_and_json_and_refuses_bad_input(settings):
    client = TestClient(create_app(settings))
    tracer = TracerProvider()
    memory = InMemorySpanExporter()
    tracer.add_span_processor(SimpleSpanProcessor(memory))
    with tracer.get_tracer("t").start_as_current_span("chat m", attributes={"gen_ai.operation.name": "chat", "http.url": "dropped"}):
        pass
    body = encode_spans(memory.get_finished_spans()).SerializeToString()

    zipped = client.post("/v1/traces", content=gzip.compress(body), headers={**PROTOBUF, "Content-Encoding": "gzip"})
    assert zipped.status_code == 200
    span = client.get("/live/poll", params={"cursor": 0}).json()["spans"][0]
    assert span["kind"] == "chat"
    assert span["attrs"] == {"gen_ai.operation.name": "chat"}, "other attributes are not kept"

    as_json = {"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "promotion gate", "traceId": "5b8efff798038103d269b633813fc60c",
               "spanId": "eee19b7ec3c1b174", "startTimeUnixNano": "1", "endTimeUnixNano": "2000000"}]}]}]}  # fmt: skip
    posted = client.post("/v1/traces", json=as_json)
    assert posted.status_code == 200
    assert posted.json() == {}
    assert client.get("/live/poll", params={"cursor": 1}).json()["spans"][0]["kind"] == "gate"

    assert client.post("/v1/traces", content=b"\xff\xfe not protobuf", headers=PROTOBUF).status_code == 400
    assert client.post("/v1/traces", content=b"nope", headers={**PROTOBUF, "Content-Encoding": "gzip"}).status_code == 400
    assert client.post("/v1/traces", content=body, headers={**PROTOBUF, "Content-Encoding": "br"}).status_code == 415
    assert client.post("/v1/traces", content=b"x" * (8 * 1024 * 1024 + 1), headers=PROTOBUF).status_code == 413
    for signal in ("metrics", "logs"):
        assert client.post(f"/v1/{signal}", content=b"", headers=PROTOBUF).status_code == 200
    assert client.get("/live/poll").json()["telemetry"]["posts"] == {"traces": 2, "metrics": 1, "logs": 1}


def test_state_and_rollouts_give_the_scene_scores_without_trajectories(live_run):
    client, outcome, _ = live_run
    state = client.get("/live/state").json()
    assert state["run"]["run_id"] == "run-live"
    assert state["run"]["status"] == "awaiting_approval"
    assert state["roles"] == {"dev": "dev", "validation": "validation", "test": ["test_id", "test_ood"]}
    assert state["config"]["submit_tool"]
    assert state["pending"] == [{"run_id": "run-live", "version": outcome.pending["version"]}]
    stages = [event["stage"] for event in state["run"]["events"]]
    assert stages[0] == "started"
    assert {"evaluated", "diagnosed", "proposed", "gated", "awaiting_approval"} <= set(stages)
    started = state["run"]["events"][0]
    assert "metadata" not in started
    assert started["limits"]["max_rounds"]
    diagnosed = next(event for event in state["run"]["events"] if event["stage"] == "diagnosed")
    assert diagnosed["clusters"]
    assert set(diagnosed["clusters"][0]) == {
        "cluster_id",
        "signature",
        "count",
        "n_cases",
        "solved_elsewhere",
        "label",
        "suspect_module",
        "rationale",
    }
    versions = {version["id"]: version for version in state["versions"]}
    candidate = versions[outcome.pending["version"]]
    assert candidate["status"] == "candidate"
    assert candidate["kind"] == "evolved"
    assert candidate["gate"]["passed"] is True
    assert candidate["gate"]["checks"]
    assert 0 <= candidate["scores"]["validation"]["pass_rate"] <= 1
    seed = versions[candidate["parent"]]
    assert seed["kind"] == "seed"
    assert seed["default"] is True
    assert client.get("/live/state", params={"run": "no-such-run"}).json()["run"]["run_id"] == "run-live", (
        "unknown run falls back to the newest"
    )

    rollouts = client.get("/live/rollouts", params={"run": "run-live"}).json()
    rows = rollouts["rollouts"]
    assert rows
    assert rollouts["last_seq"] == rows[-1]["seq"]
    assert {
        "seq",
        "ts",
        "run_id",
        "harness_version",
        "case_id",
        "split",
        "seed",
        "passed",
        "purpose",
        "reason",
        "turns",
        "input_tokens",
    } <= set(rows[0])
    assert "events" not in rows[0]
    assert "submission" not in rows[0]
    later = client.get("/live/rollouts", params={"after": rows[2]["seq"]}).json()["rollouts"]
    assert [row["seq"] for row in later] == [row["seq"] for row in rows[3:]]


def test_page_and_every_script_it_loads_are_served(settings):
    client = TestClient(create_app(settings))
    page = client.get("/live")
    assert page.status_code == 200
    assert 'href="/live"' in client.get("/").text
    for url in set(re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)):
        assert client.get(url).status_code == 200, url
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page.text, re.S).group(1))["imports"]
    assert set(imports) == {"three", "three/addons/", "gsap"}, "three.js and GSAP are vendored, not fetched from a CDN"
    for url in imports.values():
        assert url.startswith("/static/vendor/")

    def resolve(target: str) -> str:
        if target.startswith("./"):
            return f"/static/live/{target[2:]}"
        prefix = max((key for key in imports if target == key or (key.endswith("/") and target.startswith(key))), key=len)
        return imports[prefix] + target[len(prefix) :]

    scripts = sorted((STATIC_DIR / "live").glob("*.js"))
    assert [script.name for script in scripts] == ["live.js", "stage.js"]
    for script in scripts:
        targets = re.findall(r"""from '([^']+)'""", script.read_text(encoding="utf-8"))
        assert targets
        for target in targets:
            assert client.get(resolve(target)).status_code == 200, f"{script.name} imports {target}"
    state = client.get("/live/state").json()
    assert state["run"] is None, "no run yet: the page shows how to start one"
    assert [version["kind"] for version in state["versions"]] == ["seed"]
    assert state["config"]["failure_titles"]["wrongful_escalation"] == "Gave up too early", (
        "the pack names its failure reasons in plain words"
    )


def test_span_hub_is_a_bounded_ring_and_events_are_trimmed():
    hub = SpanHub(capacity=3)
    hub.add([{"end": n, "name": f"s{n}"} for n in (5, 1, 4, 2, 3)])
    spans, cursor = hub.after(0)
    assert [s["name"] for s in spans] == ["s3", "s4", "s5"], "oldest spans fall out; order follows end time"
    assert cursor == 5
    assert hub.after(-1) == ([], 5)
    assert span_kind("evolve diagnose", {}) == "stage"
    assert span_kind("anything", {"gen_ai.operation.name": "invoke_agent"}) == "agent"
    assert span_kind("unrelated", {}) == "other"

    event = compact_event({"stage": "proposed", "diff": "x" * 9000, "summary": "y" * 900, "metadata": {"secret": 1}, "seq": 4})
    assert len(event["diff"]) == 6000
    assert len(event["summary"]) == 601
    assert "metadata" not in event


def test_projection_refuses_field_names_that_are_not_identifiers(tmp_path: Path):
    table = ChainedTable(tmp_path / "t.sqlite", "rows", ("kind",))
    table.append({"kind": "a"}, {"size": 3, "big": "z" * 100})
    table.append({"kind": "b"}, {"size": 5})
    assert table.project(("size",), {"kind": "b"}) == [{"seq": 2, "ts": table.query({"kind": "b"})[0].ts, "kind": "b", "size": 5}]
    assert [row["size"] for row in table.project(("size",), after_seq=1)] == [5]
    assert table.last_seq() == 2
    with pytest.raises(ValueError, match="invalid field names"):
        table.project(("size') FROM rows; --",))
    with pytest.raises(ValueError, match="unknown columns"):
        table.project(("size",), {"nope": 1})


def test_live_flag_adds_a_second_otlp_trace_exporter_aimed_at_the_console(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    processor = telemetry.live_span_processor("http://127.0.0.1:8321/")
    try:
        assert isinstance(processor, BatchSpanProcessor)
        assert processor.span_exporter._endpoint == "http://127.0.0.1:8321/v1/traces"
    finally:
        processor.shutdown()

    seen = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RECON_CONFIG", str(Path(__file__).parents[1] / "config" / "default.toml"))
    monkeypatch.setenv("RECON_PATHS__VAR_DIR", str(tmp_path / "var"))
    monkeypatch.setenv("RECON_CONSOLE__PORT", "9911")
    monkeypatch.setattr("evolve.cli.cmd_verify_chain", lambda settings, args: seen.append(settings) or 0)
    assert main(["verify-chain"]) == 0
    assert main(["--live", "verify-chain"]) == 0
    assert seen[0].telemetry.live_endpoint is None
    assert seen[1].telemetry.live_endpoint == "http://127.0.0.1:9911"
    monkeypatch.setenv("RECON_TELEMETRY__LIVE_ENDPOINT", "http://collector:4318")
    assert main(["--live", "verify-chain"]) == 0
    assert seen[2].telemetry.live_endpoint == "http://collector:4318", "an explicit endpoint wins over --live's default"
