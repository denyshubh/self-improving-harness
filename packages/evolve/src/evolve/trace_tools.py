"""Read-only, label-safe access to dev trajectories for the diagnoser and proposer.

The paper finds that an optimizer shown only scores or short summaries stalls near the
baseline, while one that can search raw trajectories, prior harness code and diffs
finds recurring bottlenecks. The condensed examples in a brief are a starting point;
these tools let the optimizer read any step of any dev run in full and search across
all of them.

An explorer holds only the records it was built with: dev rollouts of the harness
under repair, plus passing dev rollouts of the same cases under earlier versions. It
has no handle on the trace store, so validation and test rollouts, labels and the
verifier are out of reach by construction, not by instruction.
"""

import json
from collections.abc import Iterable, Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from controlplane.traces import RolloutRecord

NO_SUBMISSION_REASONS = ("no_submission", "budget_exceeded")
MAX_RESPONSE_CHARS = 12_000
MODEL_TEXT_CHARS = 2_000
TOOL_TEXT_CHARS = 1_500


def signature_key(record: RolloutRecord) -> tuple[str, str | None]:
    """The failure signature a rollout is clustered under: verifier reason, plus how it stopped if it never submitted."""
    if record.reason in NO_SUBMISSION_REASONS:
        return record.reason, record.stop_reason[:80]
    return record.reason, None


def signature_text(record: RolloutRecord) -> str:
    reason, stop = signature_key(record)
    return f"{reason}:{stop}" if stop else reason


def _clip(text: Any, limit: int) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} …[{len(text) - limit} chars omitted]… {text[-half:]}"


def render_event(event: dict[str, Any]) -> dict[str, Any]:
    """One trajectory event as the optimizer sees it: reasoning text and tool results included."""
    kind = event.get("type")
    if kind == "model":
        return {
            "turn": event.get("turn"),
            "model_text": _clip(event.get("text"), MODEL_TEXT_CHARS),
            "tool_calls": [{"name": c.get("name"), "args": c.get("args", {})} for c in event.get("tool_calls", [])],
            "input_tokens": event.get("input_tokens", 0),
        }
    if kind == "tool":
        return {
            "turn": event.get("turn"),
            "tool": event.get("name"),
            "args": event.get("rewritten_args", event.get("args", {})),
            "status": event.get("status"),
            "raw_chars": event.get("raw_chars"),
            "result": _clip(event.get("content"), TOOL_TEXT_CHARS),
            "modules": event.get("modules", []),
        }
    if kind == "hook":
        return {k: event[k] for k in ("turn", "hook", "modules", "stop", "feedback", "rewrote_history") if event.get(k)}
    return {k: v for k, v in event.items() if k in ("turn", "type", "reason")}


def _summary(record: RolloutRecord) -> dict[str, Any]:
    return {
        "case_id": record.case_id,
        "seed": record.seed,
        "harness_version": record.harness_version,
        "passed": record.passed,
        "signature": None if record.passed else signature_text(record),
        "turns": record.turns,
        "tokens": record.total_tokens,
        "hook_errors": len(record.hook_errors),
    }


def _fit(payload: dict[str, Any], list_key: str) -> str:
    """JSON for a tool reply, dropping list items from the end until it fits the response cap."""
    items = list(payload.get(list_key, []))
    while True:
        text = json.dumps({**payload, list_key: items}, default=str)
        if len(text) <= MAX_RESPONSE_CHARS or not items:
            return text
        dropped = max(1, len(items) // 5)
        items = items[:-dropped]
        payload = {**payload, "truncated": True}


class ListRunsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signature: str | None = Field(default=None, description="Only failures with this signature.")
    passed: bool | None = Field(default=None, description="Only passing (true) or failing (false) runs.")
    limit: int = Field(default=20, ge=1, le=60)


class ReadRunArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    seed: int | None = Field(default=None, description="Seed; the first available when omitted.")
    harness_version: str | None = Field(default=None, description="Version; the harness under repair when omitted.")
    start: int = Field(default=0, ge=0, description="Index of the first event to return.")
    count: int = Field(default=25, ge=1, le=80)


class SearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=2, max_length=200, description="Case-insensitive text to find in model text, tool calls and tool results.")
    limit: int = Field(default=20, ge=1, le=60)


class TraceExplorer:
    """Search and read a fixed set of dev rollouts."""

    def __init__(self, records: Iterable[RolloutRecord], primary_version: str, lineage: Sequence[dict[str, Any]] = ()) -> None:
        self._records = sorted(records, key=lambda r: (r.harness_version != primary_version, r.case_id, r.seed))
        self._primary = primary_version
        self._lineage = list(lineage)

    @property
    def size(self) -> int:
        return len(self._records)

    def list_runs(self, signature: str | None = None, passed: bool | None = None, limit: int = 20) -> str:
        rows = [
            r
            for r in self._records
            if (passed is None or r.passed == passed) and (signature is None or (not r.passed and signature_text(r) == signature))
        ]
        return _fit({"total": len(rows), "runs": [_summary(r) for r in rows[:limit]]}, "runs")

    def read_run(self, case_id: str, seed: int | None = None, harness_version: str | None = None, start: int = 0, count: int = 25) -> str:
        version = harness_version or self._primary
        matches = [r for r in self._records if r.case_id == case_id and r.harness_version == version and (seed is None or r.seed == seed)]
        if not matches:
            available = sorted({(r.harness_version, r.seed) for r in self._records if r.case_id == case_id})
            return json.dumps({"error": "no such run", "available_version_seed_pairs": available})
        record = matches[0]
        events = [render_event(e) for e in record.events]
        return _fit(
            {
                **_summary(record),
                "verifier_reason": record.reason,
                "verifier_detail": record.detail,
                "stop_reason": record.stop_reason,
                "total_events": len(events),
                "start": start,
                "events": events[start : start + count],
            },
            "events",
        )

    def search_runs(self, text: str, limit: int = 20) -> str:
        needle = text.lower()
        hits: list[dict[str, Any]] = []
        total = 0
        for record in self._records:
            for index, event in enumerate(record.events):
                rendered = json.dumps(render_event(event), default=str)
                position = rendered.lower().find(needle)
                if position < 0:
                    continue
                total += 1
                if len(hits) < limit:
                    hits.append(
                        {
                            "case_id": record.case_id,
                            "seed": record.seed,
                            "harness_version": record.harness_version,
                            "passed": record.passed,
                            "event_index": index,
                            "turn": event.get("turn"),
                            "snippet": rendered[max(0, position - 160) : position + 160 + len(needle)],
                        }
                    )
        return _fit({"total_matches": total, "hits": hits}, "hits")

    def harness_history(self) -> str:
        return _fit({"promoted_ancestors": self._lineage}, "promoted_ancestors")

    def tools(self) -> list[BaseTool]:
        def list_runs(signature: str | None = None, passed: bool | None = None, limit: int = 20) -> str:
            return self.list_runs(signature, passed, limit)

        def read_run(case_id: str, seed: int | None = None, harness_version: str | None = None, start: int = 0, count: int = 25) -> str:
            return self.read_run(case_id, seed, harness_version, start, count)

        def search_runs(text: str, limit: int = 20) -> str:
            return self.search_runs(text, limit)

        def harness_history() -> str:
            return self.harness_history()

        return [
            StructuredTool.from_function(
                func=list_runs, name="list_runs", args_schema=ListRunsArgs,
                description="List dev runs (case, seed, version, pass/fail, failure signature, turns, tokens).",
            ),
            StructuredTool.from_function(
                func=read_run, name="read_run", args_schema=ReadRunArgs,
                description="Read the events of one dev run in full: the model's text, its tool calls and the tool results.",
            ),
            StructuredTool.from_function(
                func=search_runs, name="search_runs", args_schema=SearchArgs,
                description="Find text across every dev run's model text, tool calls and tool results.",
            ),
            StructuredTool.from_function(
                func=harness_history, name="harness_history", args_schema=_NoArgs,
                description="Earlier promoted patches in this harness's lineage: module, diff and the diagnosis behind each.",
            ),
        ]  # fmt: skip


class _NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
