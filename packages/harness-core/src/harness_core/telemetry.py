"""OpenTelemetry instrumentation (NFR-13), following the OpenTelemetry specification and
its GenAI semantic conventions.

Spans (names, kinds and attributes as the GenAI conventions define them):

* ``invoke_agent {gen_ai.agent.name}`` (INTERNAL): one task-agent episode, or one
  session of an optimizer agent (diagnoser, proposer, rewriter, reflection).
* ``chat {gen_ai.request.model}`` (CLIENT): one model call, with provider, request and
  response model, response ID, finish reasons and token usage (cache tokens included).
* ``execute_tool {gen_ai.tool.name}`` (INTERNAL): one tool call.
* ``evolve {stage}``, ``rollout batch`` and ``promotion gate`` (INTERNAL): the outer
  loop's stages, so a whole evolution round is one trace.

Failures set the span status to ERROR and ``error.type``, as the conventions require.
Message content (prompts, completions, tool arguments and results) is never recorded:
the conventions make it opt-in, and here it may hold case data.

Metrics: the GenAI client metrics ``gen_ai.client.token.usage`` and
``gen_ai.client.operation.duration`` (histograms with the conventions' bucket
boundaries), plus harness metrics in the ``harness.`` namespace: episodes by outcome,
episode duration, rollout tokens by purpose (search versus runtime cost, NFR-8), hook
errors by module, and promotion-gate decisions.

Every attribute outside an OpenTelemetry namespace uses the ``harness.`` prefix.

Export uses OTLP (``otlp``), the console (``console``) or nothing (``none``). The
standard environment variables are honoured: ``OTEL_SDK_DISABLED``, ``OTEL_SERVICE_NAME``,
``OTEL_RESOURCE_ATTRIBUTES``, ``OTEL_TRACES_EXPORTER``, ``OTEL_METRICS_EXPORTER``,
``OTEL_LOGS_EXPORTER``, ``OTEL_METRIC_EXPORT_INTERVAL`` and every ``OTEL_EXPORTER_OTLP_*``
setting (endpoint, headers, protocol, timeout, certificates), which the OTLP exporters
read themselves. Python log records are bridged to OpenTelemetry logs when a logs
exporter is configured, so they carry the active trace and span IDs.
"""

import importlib.metadata
import logging
import os
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes as gen_ai
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.semconv.attributes import error_attributes, service_attributes
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

INSTRUMENTATION_NAME = "harness_core"
TRACER_NAME = INSTRUMENTATION_NAME  # kept for callers of the earlier API
EXPORTERS = ("none", "console", "otlp")

# GenAI semantic-convention attributes.
ATTR_OPERATION = gen_ai.GEN_AI_OPERATION_NAME
ATTR_PROVIDER = gen_ai.GEN_AI_PROVIDER_NAME
ATTR_MODEL = gen_ai.GEN_AI_REQUEST_MODEL
ATTR_RESPONSE_MODEL = gen_ai.GEN_AI_RESPONSE_MODEL
ATTR_RESPONSE_ID = gen_ai.GEN_AI_RESPONSE_ID
ATTR_FINISH_REASONS = gen_ai.GEN_AI_RESPONSE_FINISH_REASONS
ATTR_INPUT_TOKENS = gen_ai.GEN_AI_USAGE_INPUT_TOKENS
ATTR_OUTPUT_TOKENS = gen_ai.GEN_AI_USAGE_OUTPUT_TOKENS
ATTR_CACHE_READ_TOKENS = gen_ai.GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS
ATTR_CACHE_CREATION_TOKENS = gen_ai.GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS
ATTR_TOKEN_TYPE = gen_ai.GEN_AI_TOKEN_TYPE
ATTR_TOOL = gen_ai.GEN_AI_TOOL_NAME
ATTR_TOOL_CALL_ID = gen_ai.GEN_AI_TOOL_CALL_ID
ATTR_TOOL_TYPE = gen_ai.GEN_AI_TOOL_TYPE
ATTR_AGENT_NAME = gen_ai.GEN_AI_AGENT_NAME
ATTR_AGENT_VERSION = gen_ai.GEN_AI_AGENT_VERSION
ATTR_CONVERSATION_ID = gen_ai.GEN_AI_CONVERSATION_ID
ATTR_ERROR_TYPE = error_attributes.ERROR_TYPE

OP_CHAT = gen_ai.GenAiOperationNameValues.CHAT.value
OP_EXECUTE_TOOL = gen_ai.GenAiOperationNameValues.EXECUTE_TOOL.value
OP_INVOKE_AGENT = gen_ai.GenAiOperationNameValues.INVOKE_AGENT.value
TOKEN_INPUT = gen_ai.GenAiTokenTypeValues.INPUT.value
TOKEN_OUTPUT = gen_ai.GenAiTokenTypeValues.OUTPUT.value

# Harness attributes, all in the ``harness.`` namespace.
ATTR_HARNESS_VERSION = "harness.version"
ATTR_CASE_ID = "harness.case.id"
ATTR_SPLIT = "harness.split"
ATTR_SEED = "harness.seed"
ATTR_TURN = "harness.turn"
ATTR_MODULE = "harness.module"
ATTR_TOOL_STATUS = "harness.tool.status"
ATTR_PURPOSE = "harness.purpose"
ATTR_RUN_ID = "harness.run.id"
ATTR_ROUND = "harness.evolve.round"
ATTR_STAGE = "harness.evolve.stage"
ATTR_OUTCOME = "harness.outcome"
ATTR_REASON = "harness.verdict.reason"
ATTR_STOP_REASON = "harness.stop_reason"
ATTR_GATE_RESULT = "harness.gate.result"
ATTR_GATE_FAILED = "harness.gate.failed_checks"
ATTR_TASKPACK = "harness.taskpack"

# Bucket boundaries recommended by the GenAI metric conventions.
TOKEN_BUCKETS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864)
DURATION_BUCKETS = (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92)

# Well-known provider names; anything else is reported as given.
_PROVIDERS = {"anthropic": gen_ai.GenAiProviderNameValues.ANTHROPIC.value, "aws.bedrock": gen_ai.GenAiProviderNameValues.AWS_BEDROCK.value}

_lock = threading.Lock()
_configured = False
log = logging.getLogger(__name__)


def _package_version() -> str:
    try:
        return importlib.metadata.version("harness-core")
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"


def provider_name(provider: str) -> str:
    return _PROVIDERS.get(provider, provider)


def _signal_exporter(signal: str, default: str) -> str:
    """The exporter for one signal: ``OTEL_<SIGNAL>_EXPORTER`` when set, else the configured default."""
    value = os.environ.get(f"OTEL_{signal}_EXPORTER", "").strip().lower() or default
    if value not in EXPORTERS:
        raise ValueError(f"unsupported {signal.lower()} exporter {value!r}; use one of {', '.join(EXPORTERS)}")
    return value


def _resource(service_name: str, attributes: Mapping[str, Any]) -> Resource:
    # Resource.create merges OTEL_RESOURCE_ATTRIBUTES and OTEL_SERVICE_NAME; the service
    # name given here is only a default, so the environment wins when it names one.
    base: dict[str, Any] = {service_attributes.SERVICE_VERSION: _package_version(), **attributes}
    if not os.environ.get("OTEL_SERVICE_NAME"):
        base[service_attributes.SERVICE_NAME] = service_name
    return Resource.create(base)


def configure_telemetry(
    service_name: str = "recon-agent",
    exporter: str = "none",
    extra_processors: Sequence[SpanProcessor] = (),
    *,
    resource_attributes: Mapping[str, Any] | None = None,
    metric_readers: Sequence[MetricReader] = (),
    metric_export_interval_s: float = 60.0,
) -> bool:
    """Install tracer, meter and (optionally) logger providers once per process.

    Returns whether providers were installed by this call. ``OTEL_SDK_DISABLED=true``
    leaves the no-op API providers in place.
    """
    global _configured
    with _lock:
        if _configured:
            return False
        if os.environ.get("OTEL_SDK_DISABLED", "").strip().lower() == "true":
            _configured = True
            return False
        if exporter not in EXPORTERS:
            raise ValueError(f"unknown telemetry exporter {exporter!r}")
        resource = _resource(service_name, resource_attributes or {})

        tracer_provider = TracerProvider(resource=resource)
        traces_exporter = _signal_exporter("TRACES", exporter)
        if traces_exporter == "console":
            tracer_provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        elif traces_exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        for processor in extra_processors:
            tracer_provider.add_span_processor(processor)
        trace.set_tracer_provider(tracer_provider)

        readers = list(metric_readers)
        metrics_exporter = _signal_exporter("METRICS", exporter)
        interval_ms = float(os.environ.get("OTEL_METRIC_EXPORT_INTERVAL") or metric_export_interval_s * 1000)
        if metrics_exporter == "console":
            readers.append(PeriodicExportingMetricReader(ConsoleMetricExporter(), export_interval_millis=interval_ms))
        elif metrics_exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

            readers.append(PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=interval_ms))
        metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=readers))

        logs_exporter = _signal_exporter("LOGS", "otlp" if exporter == "otlp" else "none")
        if logs_exporter != "none":
            _bridge_logs(resource, logs_exporter)
        _configured = True
        return True


def live_span_processor(base_url: str, *, schedule_delay_ms: float = 500.0) -> SpanProcessor:
    """A second OTLP/HTTP trace exporter, for a live viewer that wants spans within a second.

    ``base_url`` is the receiver's base address; ``/v1/traces`` is appended as OTLP/HTTP
    specifies. It is separate from the main exporter, so pointing a viewer at a run never
    takes spans away from the collector.
    """
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    exporter = OTLPSpanExporter(endpoint=base_url.rstrip("/") + "/v1/traces", timeout=5)
    return BatchSpanProcessor(exporter, schedule_delay_millis=schedule_delay_ms, max_export_batch_size=256)


def _bridge_logs(resource: Resource, exporter: str) -> None:
    """Send Python log records to OpenTelemetry logs, correlated with the active span."""
    from opentelemetry._logs import set_logger_provider
    from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor, ConsoleLogExporter

    provider = LoggerProvider(resource=resource)
    if exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

        provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter()))
    else:
        provider.add_log_record_processor(BatchLogRecordProcessor(ConsoleLogExporter()))
    set_logger_provider(provider)
    logging.getLogger().addHandler(LoggingHandler(level=logging.INFO, logger_provider=provider))


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(INSTRUMENTATION_NAME, _package_version())


# ---- instruments ---------------------------------------------------------------------


@dataclass
class _Instruments:
    token_usage: Any
    operation_duration: Any
    episodes: Any
    episode_duration: Any
    rollout_tokens: Any
    hook_errors: Any
    gate_decisions: Any


_instruments: _Instruments | None = None
_instruments_provider: Any = None


def instruments() -> _Instruments:
    """Instruments bound to the current meter provider (recreated if the provider changes)."""
    global _instruments, _instruments_provider
    provider = metrics.get_meter_provider()
    if _instruments is None or _instruments_provider is not provider:
        meter = metrics.get_meter(INSTRUMENTATION_NAME, _package_version())
        _instruments = _Instruments(
            token_usage=meter.create_histogram(
                gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE, unit="{token}",
                description="Number of input and output tokens used.", explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
            ),
            operation_duration=meter.create_histogram(
                gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION, unit="s",
                description="GenAI operation duration.", explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
            ),
            episodes=meter.create_counter("harness.episodes", unit="{episode}", description="Scored task-agent episodes by outcome."),
            episode_duration=meter.create_histogram(
                "harness.episode.duration", unit="s", description="Wall-clock time of one task-agent episode.",
                explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
            ),
            rollout_tokens=meter.create_counter(
                "harness.rollout.tokens", unit="{token}", description="Task-model tokens spent on new rollouts, by purpose."
            ),
            hook_errors=meter.create_counter("harness.hook.errors", unit="{error}", description="Harness hook errors, by module."),
            gate_decisions=meter.create_counter("harness.gate.decisions", unit="{decision}", description="Promotion-gate decisions."),
        )  # fmt: skip
        _instruments_provider = provider
    return _instruments


# ---- spans ---------------------------------------------------------------------------


def mark_error(span: Span, error: BaseException | str) -> None:
    """Record a failure as the conventions require: ERROR status plus ``error.type``."""
    kind = error if isinstance(error, str) else type(error).__qualname__
    span.set_attribute(ATTR_ERROR_TYPE, kind)
    span.set_status(Status(StatusCode.ERROR, kind))
    if isinstance(error, BaseException):
        span.record_exception(error)


def _clean(attributes: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in attributes.items() if value is not None and value != ""}


@contextmanager
def internal_span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """A plain INTERNAL span for a harness stage; exceptions mark it as failed."""
    with get_tracer().start_as_current_span(
        name, kind=SpanKind.INTERNAL, attributes=_clean(attributes or {}), record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except BaseException as exc:
            mark_error(span, exc)
            raise


@contextmanager
def agent_span(
    agent_name: str,
    *,
    provider: str | None = None,
    request_model: str | None = None,
    agent_version: str | None = None,
    conversation_id: str | None = None,
    attributes: Mapping[str, Any] | None = None,
) -> Iterator[Span]:
    """``invoke_agent {agent}``: one agent session."""
    attrs = {
        ATTR_OPERATION: OP_INVOKE_AGENT,
        ATTR_AGENT_NAME: agent_name,
        ATTR_PROVIDER: provider_name(provider) if provider else None,
        ATTR_MODEL: request_model,
        ATTR_AGENT_VERSION: agent_version,
        ATTR_CONVERSATION_ID: conversation_id,
        **(attributes or {}),
    }
    with internal_span(f"{OP_INVOKE_AGENT} {agent_name}", attrs) as span:
        yield span


@dataclass
class ChatCall:
    """One ``chat`` span in flight. Call :meth:`finish` with what the response reported."""

    span: Span
    provider: str
    request_model: str
    started: float = field(default_factory=time.monotonic)
    response_model: str | None = None

    def finish(
        self,
        *,
        response_model: str | None = None,
        response_id: str | None = None,
        finish_reasons: Sequence[str] = (),
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cache_read_tokens: int | None = None,
        cache_creation_tokens: int | None = None,
    ) -> None:
        self.response_model = response_model
        attrs = _clean(
            {
                ATTR_RESPONSE_MODEL: response_model,
                ATTR_RESPONSE_ID: response_id,
                ATTR_INPUT_TOKENS: input_tokens,
                ATTR_OUTPUT_TOKENS: output_tokens,
                ATTR_CACHE_READ_TOKENS: cache_read_tokens,
                ATTR_CACHE_CREATION_TOKENS: cache_creation_tokens,
            }
        )
        if finish_reasons:
            attrs[ATTR_FINISH_REASONS] = list(finish_reasons)
        self.span.set_attributes(attrs)
        metric_attrs = self._metric_attributes()
        usage = instruments().token_usage
        if input_tokens is not None:
            usage.record(input_tokens, {**metric_attrs, ATTR_TOKEN_TYPE: TOKEN_INPUT})
        if output_tokens is not None:
            usage.record(output_tokens, {**metric_attrs, ATTR_TOKEN_TYPE: TOKEN_OUTPUT})

    def _metric_attributes(self) -> dict[str, Any]:
        return _clean(
            {
                ATTR_OPERATION: OP_CHAT,
                ATTR_PROVIDER: provider_name(self.provider),
                ATTR_MODEL: self.request_model,
                ATTR_RESPONSE_MODEL: self.response_model,
            }
        )


@contextmanager
def chat_span(provider: str, request_model: str, attributes: Mapping[str, Any] | None = None) -> Iterator[ChatCall]:
    """``chat {model}`` (CLIENT): one model call, with the GenAI client metrics recorded on exit."""
    attrs = {ATTR_OPERATION: OP_CHAT, ATTR_PROVIDER: provider_name(provider), ATTR_MODEL: request_model, **(attributes or {})}
    with get_tracer().start_as_current_span(
        f"{OP_CHAT} {request_model}", kind=SpanKind.CLIENT, attributes=_clean(attrs), record_exception=False, set_status_on_exception=False
    ) as span:
        call = ChatCall(span, provider, request_model)
        error: str | None = None
        try:
            yield call
        except BaseException as exc:
            error = type(exc).__qualname__
            mark_error(span, exc)
            raise
        finally:
            duration_attrs = call._metric_attributes()
            if error:
                duration_attrs[ATTR_ERROR_TYPE] = error
            instruments().operation_duration.record(time.monotonic() - call.started, duration_attrs)


@contextmanager
def tool_span(tool_name: str, call_id: str | None = None, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """``execute_tool {tool}`` (INTERNAL): one tool call."""
    attrs = {
        ATTR_OPERATION: OP_EXECUTE_TOOL,
        ATTR_TOOL: tool_name,
        ATTR_TOOL_CALL_ID: call_id,
        ATTR_TOOL_TYPE: "function",
        **(attributes or {}),
    }
    with internal_span(f"{OP_EXECUTE_TOOL} {tool_name}", attrs) as span:
        yield span


# ---- harness metrics -----------------------------------------------------------------


def record_episode(
    *, outcome: str, reason: str, split: str, harness_version: str, request_model: str, provider: str, duration_s: float
) -> None:
    attrs = {
        ATTR_OUTCOME: outcome,
        ATTR_REASON: reason,
        ATTR_SPLIT: split,
        ATTR_HARNESS_VERSION: harness_version,
        ATTR_MODEL: request_model,
        ATTR_PROVIDER: provider_name(provider),
    }
    instruments().episodes.add(1, attrs)
    instruments().episode_duration.record(duration_s, attrs)


def record_rollout_tokens(*, purpose: str, input_tokens: int, output_tokens: int, request_model: str) -> None:
    base = {ATTR_PURPOSE: purpose, ATTR_MODEL: request_model}
    instruments().rollout_tokens.add(input_tokens, {**base, ATTR_TOKEN_TYPE: TOKEN_INPUT})
    instruments().rollout_tokens.add(output_tokens, {**base, ATTR_TOKEN_TYPE: TOKEN_OUTPUT})


def record_hook_errors(modules: Sequence[str], harness_version: str) -> None:
    for module in modules:
        instruments().hook_errors.add(1, {ATTR_MODULE: module, ATTR_HARNESS_VERSION: harness_version})


def record_gate_decision(*, passed: bool, failed_checks: Sequence[str]) -> None:
    attrs: dict[str, Any] = {ATTR_GATE_RESULT: "pass" if passed else "fail"}
    if failed_checks:
        attrs[ATTR_GATE_FAILED] = ",".join(sorted(failed_checks))
    instruments().gate_decisions.add(1, attrs)
