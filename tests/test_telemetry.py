"""OpenTelemetry: GenAI semantic conventions for spans and metrics, standard OTEL_* configuration."""

import pytest
from opentelemetry import trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from harness_core import telemetry


@pytest.fixture
def spans() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def metric_reader(monkeypatch: pytest.MonkeyPatch) -> InMemoryMetricReader:
    """A private meter provider, so the test does not depend on the process-wide one."""
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    monkeypatch.setattr(telemetry.metrics, "get_meter_provider", lambda: provider)
    monkeypatch.setattr(telemetry.metrics, "get_meter", lambda name, version=None: provider.get_meter(name, version))
    monkeypatch.setattr(telemetry, "_instruments", None)
    return reader


def _points(reader: InMemoryMetricReader) -> dict[str, list]:
    data = reader.get_metrics_data()
    found: dict[str, list] = {}
    for resource_metrics in data.resource_metrics if data else []:
        for scope in resource_metrics.scope_metrics:
            for metric in scope.metrics:
                found.setdefault(metric.name, []).extend(metric.data.data_points)
    return found


def test_chat_span_and_client_metrics_follow_the_genai_conventions(spans, metric_reader):
    with telemetry.chat_span("anthropic", "claude-sonnet-5-5", {telemetry.ATTR_CASE_ID: "CASE-1"}) as chat:
        chat.finish(response_model="claude-sonnet-5-5-20261101", response_id="msg_1", finish_reasons=["end_turn"],
                    input_tokens=120, output_tokens=30, cache_read_tokens=100)  # fmt: skip
    span = next(s for s in spans.get_finished_spans() if s.name == "chat claude-sonnet-5-5")
    assert span.kind == SpanKind.CLIENT
    assert span.attributes["gen_ai.operation.name"] == "chat"
    assert span.attributes["gen_ai.provider.name"] == "anthropic"
    assert span.attributes["gen_ai.response.model"] == "claude-sonnet-5-5-20261101"
    assert span.attributes["gen_ai.response.id"] == "msg_1"
    assert tuple(span.attributes["gen_ai.response.finish_reasons"]) == ("end_turn",)
    assert span.attributes["gen_ai.usage.cache_read.input_tokens"] == 100
    points = _points(metric_reader)
    usage = {p.attributes["gen_ai.token.type"]: p for p in points["gen_ai.client.token.usage"]}
    assert usage["input"].sum == 120
    assert usage["output"].sum == 30
    assert usage["input"].attributes["gen_ai.request.model"] == "claude-sonnet-5-5"
    assert tuple(usage["input"].explicit_bounds) == tuple(float(b) for b in telemetry.TOKEN_BUCKETS)
    duration = points["gen_ai.client.operation.duration"][0]
    assert duration.count == 1
    assert "error.type" not in duration.attributes


def test_failures_set_error_status_and_error_type(spans, metric_reader):
    with pytest.raises(TimeoutError), telemetry.chat_span("anthropic", "claude-haiku-5-5"):
        raise TimeoutError("slow")
    with telemetry.tool_span("calculate", "call-1") as span:
        telemetry.mark_error(span, "tool_error")
    finished = {s.name: s for s in spans.get_finished_spans()}
    chat, tool = finished["chat claude-haiku-5-5"], finished["execute_tool calculate"]
    assert chat.status.status_code == StatusCode.ERROR
    assert chat.attributes["error.type"] == "TimeoutError"
    assert chat.events
    assert chat.events[0].name == "exception"
    assert tool.status.status_code == StatusCode.ERROR
    assert tool.attributes["error.type"] == "tool_error"
    duration = _points(metric_reader)["gen_ai.client.operation.duration"][0]
    assert duration.attributes["error.type"] == "TimeoutError"


def test_harness_metrics_separate_search_and_runtime_tokens(metric_reader):
    telemetry.record_rollout_tokens(purpose="evolve:dev", input_tokens=900, output_tokens=100, request_model="m")
    telemetry.record_rollout_tokens(purpose="report", input_tokens=50, output_tokens=5, request_model="m")
    telemetry.record_episode(outcome="passed", reason="ok", split="dev", harness_version="h1", request_model="m", provider="anthropic",
                             duration_s=3.2)  # fmt: skip
    telemetry.record_gate_decision(passed=False, failed_checks=["tokens_within_budget"])
    telemetry.record_hook_errors(["verify"], "h1")
    points = _points(metric_reader)
    by_purpose = {(p.attributes["harness.purpose"], p.attributes["gen_ai.token.type"]): p.value for p in points["harness.rollout.tokens"]}
    assert by_purpose[("evolve:dev", "input")] == 900
    assert by_purpose[("report", "output")] == 5
    assert points["harness.episodes"][0].attributes["harness.outcome"] == "passed"
    assert points["harness.gate.decisions"][0].attributes["harness.gate.failed_checks"] == "tokens_within_budget"
    assert points["harness.hook.errors"][0].attributes["harness.module"] == "verify"
    assert all(name.startswith(("gen_ai.", "harness.")) for name in points)


def test_standard_otel_environment_variables_are_honoured(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OTEL_TRACES_EXPORTER", "otlp")
    assert telemetry._signal_exporter("TRACES", "none") == "otlp"
    assert telemetry._signal_exporter("METRICS", "console") == "console"
    monkeypatch.setenv("OTEL_LOGS_EXPORTER", "zipkin")
    with pytest.raises(ValueError, match="unsupported logs exporter"):
        telemetry._signal_exporter("LOGS", "none")

    monkeypatch.setenv("OTEL_SERVICE_NAME", "recon-prod")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "deployment.environment.name=staging")
    resource = telemetry._resource("recon-agent", {"harness.taskpack": "recon"})
    assert resource.attributes["service.name"] == "recon-prod", "OTEL_SERVICE_NAME wins over the configured default"
    assert resource.attributes["deployment.environment.name"] == "staging"
    assert resource.attributes["harness.taskpack"] == "recon"
    assert resource.attributes["service.version"]
    monkeypatch.delenv("OTEL_SERVICE_NAME")
    assert telemetry._resource("recon-agent", {}).attributes["service.name"] == "recon-agent"


def test_sdk_disabled_installs_nothing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(telemetry, "_configured", False)
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    before = trace.get_tracer_provider()
    assert telemetry.configure_telemetry(exporter="otlp") is False
    assert trace.get_tracer_provider() is before
    monkeypatch.setattr(telemetry, "_configured", False)
    monkeypatch.delenv("OTEL_SDK_DISABLED")
    with pytest.raises(ValueError, match="unknown telemetry exporter"):
        telemetry.configure_telemetry(exporter="jaeger")


def test_otlp_exporters_are_available():
    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    assert OTLPSpanExporter
    assert OTLPMetricExporter
    assert OTLPLogExporter


def test_optimizer_agents_emit_invoke_agent_and_chat_spans(spans, seed_harness, pack):
    from evolve.models import ModelHandle
    from evolve.proposer import propose
    from tests.helpers import ScriptedModel
    from tests.test_evolve import _cluster

    model = ScriptedModel(script=[])
    propose(
        harness=seed_harness, cluster=_cluster(), evidence=[], budget=60, blocked_literals=frozenset(), blocked_patterns=(),
        submit_tool_name=pack.submit_tool_name, handle=ModelHandle(model, "scripted", provider="anthropic", request_model="claude-opus-5-5"),
        max_attempts=1, max_model_calls=3,
    )  # fmt: skip
    finished = spans.get_finished_spans()
    agent = next(s for s in finished if s.name == "invoke_agent proposer")
    chat = next(s for s in finished if s.name == "chat claude-opus-5-5")
    assert agent.attributes["gen_ai.agent.version"] == seed_harness.version_id
    assert agent.attributes["harness.module"] == "control"
    assert chat.parent is not None
    assert chat.parent.span_id == agent.context.span_id
