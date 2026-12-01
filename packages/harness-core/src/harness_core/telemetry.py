"""OpenTelemetry wiring (NFR-13).

Every model and tool call emits a span tagged with harness version, case ID and the
modules that intervened. v1 exports to the console or nowhere; any OTLP-compatible
processor (LangSmith, CloudWatch, AgentCore Observability) can be attached later
through ``extra_processors`` without touching the runtime.
"""

import threading
from collections.abc import Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

TRACER_NAME = "harness_core"

ATTR_HARNESS_VERSION = "harness.version"
ATTR_CASE_ID = "case.id"
ATTR_MODULE = "harness.module"
ATTR_MODEL = "gen_ai.request.model"
ATTR_TOOL = "gen_ai.tool.name"
ATTR_INPUT_TOKENS = "gen_ai.usage.input_tokens"
ATTR_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"

_lock = threading.Lock()
_configured = False


def configure_telemetry(
    service_name: str = "recon-agent",
    exporter: str = "none",
    extra_processors: Sequence[SpanProcessor] = (),
) -> None:
    """Install a tracer provider once per process. ``exporter`` is ``none`` or ``console``."""
    global _configured
    with _lock:
        if _configured:
            return
        provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if exporter == "console":
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        elif exporter != "none":
            raise ValueError(f"unknown telemetry exporter {exporter!r}")
        for processor in extra_processors:
            provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
        _configured = True


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)
