"""Live view (``/live``): tells a run as a five-scene story on a three.js stage.

Two sources feed it, each used for what it is the record of:

* **OpenTelemetry spans**, received over OTLP/HTTP at ``/v1/traces`` (protobuf or JSON,
  gzip allowed). This is the standard OTLP path, so a run with ``telemetry.live_endpoint``
  set (``recon --live ...``), or any collector that forwards traces here, supplies the
  "working right now" signals: model calls and tool calls. There is no custom monitoring
  channel. Spans are held in memory only (a bounded ring) and are never the audit
  record. ``/v1/metrics`` and ``/v1/logs`` are acknowledged and not stored.
* **The registry and trace store**, read-only, supply what telemetry must not be trusted
  for: versions, lineage, scores, gate decisions and each rollout's verdict.

The page polls ``/live/poll`` (new spans and the two chain heads) and refetches
``/live/state`` and ``/live/rollouts`` when a head moves. The receiver takes no
credentials: the console binds to localhost, and behind a proxy the ``/v1/*`` paths
should be reachable only by the collector.
"""

import gzip
import io
import secrets
import threading
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google.protobuf import json_format
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import ExportMetricsServiceResponse
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest, ExportTraceServiceResponse

from controlplane.registry import VersionView
from evolve.config import Settings
from evolve.models import ConfigError, load_taskpack
from evolve.services import ControlPlane
from harness_core.taskpack import SplitRoles, split_roles, split_title

STATIC_DIR = Path(__file__).with_name("static")
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_DECODED_BYTES = 32 * 1024 * 1024
SPAN_CAPACITY = 6000
POLL_LIMIT = 1500
KEPT_ATTRIBUTE_PREFIXES = ("gen_ai.", "harness.", "error.")
STATUS_ERROR = 2  # opentelemetry.proto.trace.v1.Status.STATUS_CODE_ERROR
CLUSTER_FIELDS = ("cluster_id", "signature", "count", "n_cases", "solved_elsewhere", "label", "suspect_module", "rationale")
STATS_FIELDS = ("pass_rate", "pass_rate_spread", "tokens_per_case", "tokens_per_solved", "n_cases", "n_seeds")


class SpanHub:
    """Bounded in-memory ring of recent spans, read by cursor. Thread-safe."""

    def __init__(self, capacity: int = SPAN_CAPACITY) -> None:
        self._lock = threading.Lock()
        self._spans: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._cursor = 0
        self.epoch = secrets.token_hex(4)  # changes when the console restarts, so pages reset their cursor
        self.posts = {"traces": 0, "metrics": 0, "logs": 0}

    def add(self, spans: list[dict[str, Any]]) -> None:
        with self._lock:
            self.posts["traces"] += 1
            for span in sorted(spans, key=lambda s: s["end"]):
                self._cursor += 1
                self._spans.append({"id": self._cursor, **span})

    def count(self, signal: str) -> None:
        with self._lock:
            self.posts[signal] += 1

    def after(self, cursor: int, limit: int = POLL_LIMIT) -> tuple[list[dict[str, Any]], int]:
        """Spans newer than ``cursor`` (oldest first, at most ``limit``) and the cursor to send next.

        A negative cursor means "from now": nothing is replayed to a page that just opened.
        """
        with self._lock:
            if cursor < 0 or cursor > self._cursor:
                return [], self._cursor
            fresh = [span for span in self._spans if span["id"] > cursor][:limit]
            return fresh, (fresh[-1]["id"] if fresh else cursor)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"epoch": self.epoch, "spans": self._cursor, "posts": dict(self.posts)}


# ---- OTLP/HTTP decoding --------------------------------------------------------------


def _decompress(body: bytes, encoding: str) -> bytes:
    if encoding in ("", "identity"):
        return body
    if encoding != "gzip":
        raise HTTPException(415, f"unsupported content-encoding {encoding!r}")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
            decoded = stream.read(MAX_DECODED_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise HTTPException(400, "body is not valid gzip") from exc
    if len(decoded) > MAX_DECODED_BYTES:
        raise HTTPException(413, "decoded body too large")
    return decoded


def _any_value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    if kind == "string_value":
        return value.string_value[:200]
    if kind in ("bool_value", "int_value", "double_value"):
        return getattr(value, kind)
    if kind == "array_value":
        return [_any_value(item) for item in value.array_value.values[:16]]
    return None


def span_kind(name: str, attributes: dict[str, Any]) -> str:
    """What a span is to the scene, from its GenAI operation name or its harness span name."""
    operation = attributes.get("gen_ai.operation.name")
    if operation == "chat":
        return "chat"
    if operation == "execute_tool":
        return "tool"
    if operation == "invoke_agent":
        return "agent"
    if name.startswith("evolve "):
        return "stage"
    return {"rollout batch": "batch", "promotion gate": "gate"}.get(name, "other")


def compact_spans(request: ExportTraceServiceRequest) -> list[dict[str, Any]]:
    """The fields the scene needs from each span. Only ``gen_ai.*``, ``harness.*`` and ``error.*`` attributes are kept."""
    spans = []
    for resource_spans in request.resource_spans:
        service = next((kv.value.string_value for kv in resource_spans.resource.attributes if kv.key == "service.name"), "")
        for scope_spans in resource_spans.scope_spans:
            for span in scope_spans.spans:
                attributes = {kv.key: _any_value(kv.value) for kv in span.attributes if kv.key.startswith(KEPT_ATTRIBUTE_PREFIXES)}
                spans.append(
                    {
                        "trace": span.trace_id.hex(),
                        "span": span.span_id.hex(),
                        "parent": span.parent_span_id.hex() or None,
                        "name": span.name[:120],
                        "kind": span_kind(span.name, attributes),
                        "start": span.start_time_unix_nano // 1_000_000,
                        "end": span.end_time_unix_nano // 1_000_000,
                        "error": span.status.code == STATUS_ERROR,
                        "service": service[:80],
                        "attrs": attributes,
                    }
                )
    return spans


def decode_traces(body: bytes, content_type: str, encoding: str = "") -> ExportTraceServiceRequest:
    """Parse an OTLP/HTTP trace export (binary protobuf, or the JSON encoding)."""
    message = ExportTraceServiceRequest()
    raw = _decompress(body, encoding.strip().lower())
    try:
        if "json" in content_type:
            # json_format reads the hex trace and span IDs of OTLP JSON as base64. The bytes
            # differ from the true IDs, but consistently, so parent links still line up.
            json_format.Parse(raw, message, ignore_unknown_fields=True)
        else:
            message.ParseFromString(raw)
    except (DecodeError, json_format.ParseError, UnicodeDecodeError) as exc:
        raise HTTPException(400, "body is not a valid OTLP trace export") from exc
    return message


def _otlp_response(message: Any, content_type: str) -> Response:
    if "json" in content_type:
        return Response(json_format.MessageToJson(message), media_type="application/json")
    return Response(message.SerializeToString(), media_type="application/x-protobuf")


async def _read_body(request: Request) -> bytes:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise HTTPException(413, "body too large")
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HTTPException(413, "body too large")
    return body


# ---- control-plane snapshot ----------------------------------------------------------


def _trim(value: Any, limit: int = 600) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, dict):
        return {key: _trim(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_trim(item, limit) for item in value[:40]]
    return value


def _stats(stats: dict[str, Any] | None) -> dict[str, Any] | None:
    return {name: stats.get(name) for name in STATS_FIELDS} if stats else None


def _cluster(cluster: dict[str, Any]) -> dict[str, Any]:
    out = {name: cluster.get(name) for name in CLUSTER_FIELDS}
    if isinstance(out["solved_elsewhere"], (list, tuple)):
        out["solved_elsewhere"] = len(out["solved_elsewhere"])
    return _trim(out, 400)


def compact_event(event: dict[str, Any]) -> dict[str, Any]:
    """One run event without its bulky parts (trajectories, metadata, long diffs)."""
    skipped = ("metadata", "diff", "clusters", "dev", "trace_head", "registry_head")
    out = _trim({key: value for key, value in event.items() if key not in skipped})
    if "diff" in event:
        out["diff"] = str(event["diff"])[:6000]
    if "clusters" in event:
        out["clusters"] = [_cluster(cluster) for cluster in event["clusters"][:12]]
    if "dev" in event:
        out["dev"] = _stats(event["dev"])
    if event.get("stage") == "started":
        out["limits"] = (event.get("metadata") or {}).get("limits")
    return out


def run_status(events: list[dict[str, Any]]) -> str:
    last = events[-1]["stage"] if events else ""
    if last == "finished":
        return "finished"
    if last == "awaiting_approval":
        return "awaiting_approval"
    return "failed" if last == "resume_failed" else "running"


def compact_version(view: VersionView, task_model: str) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for key, stats in sorted(view.scores.items()):
        split, _, model = key.partition("@")
        if model == task_model or split not in scores:
            scores[split] = _stats(stats)
    diagnosis = view.diagnosis or {}
    kind = "baseline" if "baseline" in diagnosis else "ablation" if "ablation_of" in diagnosis else "evolved" if view.parent_id else "seed"
    gate = None
    if view.gate:
        gate = {
            "passed": bool(view.gate.get("passed")),
            "checks": [
                {"name": check.get("name"), "passed": bool(check.get("passed")), "detail": str(check.get("detail", ""))[:220]}
                for check in view.gate.get("checks", [])
            ],
        }
    return {
        "id": view.version_id, "parent": view.parent_id, "module": view.module, "status": view.status, "default": view.is_default,
        "kind": kind, "created_at": view.created_at, "created_by": view.created_by, "run_id": view.run_id,
        "signature": diagnosis.get("signature"), "label": diagnosis.get("label"), "scores": scores, "gate": gate,
    }  # fmt: skip


def snapshot(
    plane: ControlPlane,
    settings: Settings,
    roles: SplitRoles,
    titles: dict[str, str],
    run_id: str | None = None,
    submit_tool: str = "",
    failure_titles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Everything the scene needs from the audit record, for one run (the newest by default)."""
    registry = plane.registry
    run_ids = registry.run_ids()
    runs = []
    selected: list[dict[str, Any]] = []
    chosen = run_id if run_id in run_ids else (run_ids[-1] if run_ids else None)
    for candidate in run_ids:
        events = registry.run_events(candidate)
        if not events:
            continue
        runs.append({"run_id": candidate, "started": events[0]["ts"], "last": events[-1]["ts"], "status": run_status(events),
                     "rounds": 1 + max(int(e.get("round", 0)) for e in events)})  # fmt: skip
        if candidate == chosen:
            selected = events
    task_model = settings.models.model_id("task")
    if settings.models.provider == "simulated":
        task_model = f"simulated:{task_model}"
    return {
        "heads": {"registry": registry.head(), "traces": plane.traces.head()},
        "default_version": registry.default_version(),
        "roles": {"dev": roles.dev, "validation": roles.validation, "test": list(roles.test)},
        "titles": titles,
        "config": {
            "task_model": task_model, "submit_tool": submit_tool, "failure_titles": failure_titles or {}, "optimizer_model": settings.models.model_id("optimizer"),
            "max_rounds": settings.evolution.max_rounds, "concurrency": settings.runner.concurrency, "n_seeds": settings.runner.n_seeds,
            "token_ratio_to_seed": settings.gate.max_tokens_ratio_to_seed, "token_ceiling": settings.gate.max_mean_tokens_per_case,
        },
        "runs": runs,
        "run": {"run_id": chosen, "status": run_status(selected), "events": [compact_event(e) for e in selected]} if chosen else None,
        "versions": [compact_version(view, task_model) for view in registry.versions()],
        "pending": [{"run_id": a.run_id, "version": a.version_id} for a in registry.pending_approvals()],
    }  # fmt: skip


# ---- routes --------------------------------------------------------------------------


def register_live(app: FastAPI, plane: ControlPlane, settings: Settings) -> SpanHub:
    """Add the live view, its JSON endpoints and the OTLP/HTTP receiver to the console."""
    hub = SpanHub()
    cache: dict[str, Any] = {}
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def pack_info() -> tuple[SplitRoles, dict[str, str], str, dict[str, str]]:
        if "roles" not in cache:
            try:
                pack = load_taskpack(settings)
            except ConfigError, FileNotFoundError:
                return SplitRoles(), {}, "", {}  # not initialised yet: try again on the next request
            roles = split_roles(pack)
            cache["roles"] = roles
            cache["titles"] = {name: split_title(pack, name) for name in (roles.dev, roles.validation, *roles.test)}
            cache["submit_tool"] = str(getattr(pack, "submit_tool_name", ""))
            # Optional task-pack member: plain-language names for its own failure reasons.
            cache["failure_titles"] = {str(k): str(v) for k, v in (getattr(pack, "failure_titles", None) or {}).items()}
        return cache["roles"], cache["titles"], cache["submit_tool"], cache["failure_titles"]

    @app.get("/live")
    def live_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "live" / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})

    @app.get("/live/state")
    def live_state(run: str | None = None) -> dict[str, Any]:
        roles, titles, submit_tool, failure_titles = pack_info()
        return {**snapshot(plane, settings, roles, titles, run, submit_tool, failure_titles), "telemetry": hub.stats()}

    @app.get("/live/rollouts")
    def live_rollouts(after: int = 0, run: str | None = None, limit: int = 5000) -> dict[str, Any]:
        rows = plane.traces.summaries(after_seq=max(after, 0), run_id=run or None, limit=min(max(limit, 1), 20_000))
        return {"rollouts": rows, "last_seq": plane.traces.last_seq()}

    @app.get("/live/poll")
    def live_poll(cursor: int = -1) -> dict[str, Any]:
        spans, cursor = hub.after(cursor)
        return {
            "cursor": cursor, "spans": spans, "telemetry": hub.stats(),
            "heads": {"registry": plane.registry.head(), "traces": plane.traces.head()},
        }  # fmt: skip

    @app.post("/v1/traces")
    async def otlp_traces(request: Request) -> Response:
        content_type = request.headers.get("content-type", "")
        message = decode_traces(await _read_body(request), content_type, request.headers.get("content-encoding", ""))
        hub.add(compact_spans(message))
        return _otlp_response(ExportTraceServiceResponse(), content_type)

    @app.post("/v1/metrics")
    async def otlp_metrics(request: Request) -> Response:
        await _read_body(request)
        hub.count("metrics")
        return _otlp_response(ExportMetricsServiceResponse(), request.headers.get("content-type", ""))

    @app.post("/v1/logs")
    async def otlp_logs(request: Request) -> Response:
        await _read_body(request)
        hub.count("logs")
        return _otlp_response(ExportLogsServiceResponse(), request.headers.get("content-type", ""))

    return hub
