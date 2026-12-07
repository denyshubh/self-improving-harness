# 0018: OpenTelemetry for all tracing and monitoring

**Status:** Accepted, 2026-12-03. Refines NFR-13.

## Context
Monitoring and tracing must follow OpenTelemetry strictly so that any backend
(LangSmith, CloudWatch, AgentCore Observability, Grafana, Datadog) can take the data
without custom adapters. The v1 spans used ad hoc names (`harness.model_call`), a
non-namespaced attribute (`case.id`), no metrics and no OTLP export.

## Decision
- **Spans follow the GenAI semantic conventions**, using the constants from
  `opentelemetry-semantic-conventions` rather than hand-typed strings:
  - `invoke_agent {gen_ai.agent.name}` (INTERNAL) per task episode (`gen_ai.agent.name`
    is the task pack, `gen_ai.agent.version` the harness version,
    `gen_ai.conversation.id` per episode) and per optimizer session (`diagnoser`,
    `proposer`, `rewriter`).
  - `chat {gen_ai.request.model}` (CLIENT) per model call: `gen_ai.operation.name`,
    `gen_ai.provider.name`, request and response model, response ID, finish reasons,
    input, output and cache token usage.
  - `execute_tool {gen_ai.tool.name}` (INTERNAL) per tool call with
    `gen_ai.tool.call.id` and `gen_ai.tool.type`.
  - Failures set ERROR status and `error.type`, and record the exception.
- **Outer-loop spans**: `evolve {stage}` per graph node, `rollout batch`, and
  `promotion gate`, so one evolution round is one trace. Episode spans nest under their
  batch.
- **Metrics**: `gen_ai.client.token.usage` and `gen_ai.client.operation.duration` with
  the conventions' attributes and bucket boundaries; harness metrics
  `harness.episodes`, `harness.episode.duration`, `harness.rollout.tokens` (by
  `harness.purpose`, so search and runtime cost stay separate), `harness.hook.errors`
  and `harness.gate.decisions`.
- **Namespacing**: every attribute or metric outside an OpenTelemetry namespace starts
  with `harness.`.
- **No message content.** Prompts, completions and tool arguments and results are not
  recorded; the conventions make content opt-in and it may hold case data. The trace
  store remains the place for trajectories.
- **Export**: `telemetry.exporter` is `none`, `console` or `otlp` (OTLP/HTTP for traces,
  metrics and logs). Standard variables win: `OTEL_SDK_DISABLED`, `OTEL_SERVICE_NAME`,
  `OTEL_RESOURCE_ATTRIBUTES`, `OTEL_TRACES_EXPORTER`, `OTEL_METRICS_EXPORTER`,
  `OTEL_LOGS_EXPORTER`, `OTEL_METRIC_EXPORT_INTERVAL` and all `OTEL_EXPORTER_OTLP_*`.
  The resource carries `service.name`, `service.version` and `harness.taskpack`.
  Python logs are bridged to OpenTelemetry logs when a logs exporter is set, so they
  carry trace and span IDs.
- New pinned dependencies: `opentelemetry-exporter-otlp-proto-http==1.45.2` and
  `opentelemetry-semantic-conventions==0.66b2`.

## Consequences
- The GenAI conventions are still marked Development upstream. Names come from the
  pinned semantic-conventions package, so an upgrade that renames them shows up as a
  test failure, not silent drift.
- The registry and trace store stay the audit record (NFR-2, NFR-14). Telemetry is for
  operations and is not tamper-evident.
- The logs bridge uses the SDK's `_logs` module, which is still experimental upstream.
