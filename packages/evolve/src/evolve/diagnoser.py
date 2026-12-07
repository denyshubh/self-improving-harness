"""Diagnoser (F10, FR-15, FR-16, FR-17).

Clustering is deterministic: failed dev rollouts are grouped by verifier reason (and,
for episodes that never submitted, by how they stopped). Labelling each cluster as a
harness fault or a model limit is done by the optimizer model, with a transparent
rule-based fallback. Only harness-fault clusters are handed to the proposer.

The labeller follows the paper's attribution rule: a failure is the harness's when the
model's reasoning was on track (or the case is solved on another try) but tooling,
context or stopping let it down; it is a model limit when tools ran cleanly and the
observations stayed in context, yet the reasoning was wrong. Beyond the condensed
examples it can search and read every dev trajectory in full (``trace_tools``).
"""

import json
import logging
from collections import defaultdict
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from controlplane.traces import RolloutRecord
from evolve.models import ModelHandle
from evolve.models import limited_middleware as _limited
from evolve.trace_tools import NO_SUBMISSION_REASONS, TraceExplorer, signature_key
from harness_core.contract import MODULE_NAMES
from harness_core.middleware import usage_tokens
from harness_core.store import LoadedHarness
from harness_core.telemetry import agent_span

log = logging.getLogger(__name__)

Label = Literal["harness_fault", "model_limit"]
__all__ = ["NO_SUBMISSION_REASONS", "Cluster", "cluster_failures", "condense", "diagnose"]
STEP_TEXT_CHARS = 200


class Cluster(BaseModel):
    model_config = ConfigDict(frozen=True)

    cluster_id: str
    signature: str
    reason: str
    stop_reason: str | None
    count: int
    share: float
    example_case_ids: tuple[str, ...]
    mean_turns: float
    hook_errors: int
    # Distinct dev cases in the cluster, all of them, and how many of those cases pass on
    # another seed or under another version: the paper's "solved on retry" signal.
    n_cases: int = 0
    member_case_ids: tuple[str, ...] = ()
    solved_elsewhere: int = 0
    label: Label | None = None
    suspect_module: str | None = None
    rationale: str = ""
    labelled_by: str = ""


class ClusterLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster_id: str
    label: Label = Field(description="harness_fault if tooling, context or stopping failed; model_limit otherwise.")
    suspect_module: Literal["context", "control", "action", "verify"] | None = Field(
        default=None, description="Module most likely able to fix a harness fault."
    )
    rationale: str = Field(max_length=600)


class DiagnosisArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: list[ClusterLabel]


_signature = signature_key


def cluster_failures(records: list[RolloutRecord], max_clusters: int = 5) -> list[Cluster]:
    """Group failed rollouts by verifier reason; at most ``max_clusters``, largest first (FR-15)."""
    failed = [r for r in records if not r.passed]
    groups: dict[tuple[str, str | None], list[RolloutRecord]] = defaultdict(list)
    for record in failed:
        groups[_signature(record)].append(record)
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0][0], item[0][1] or ""))
    clusters = []
    for index, ((reason, stop), members) in enumerate(ordered[:max_clusters], 1):
        cases = tuple(dict.fromkeys(r.case_id for r in sorted(members, key=lambda r: (r.case_id, r.seed))))
        clusters.append(
            Cluster(
                cluster_id=f"C{index}",
                signature=f"{reason}:{stop}" if stop else reason,
                reason=reason,
                stop_reason=stop,
                count=len(members),
                share=len(members) / len(failed),
                example_case_ids=cases[:5],
                n_cases=len(cases),
                member_case_ids=cases,
                mean_turns=sum(r.turns for r in members) / len(members),
                hook_errors=sum(len(r.hook_errors) for r in members),
            )
        )
    return clusters


def condense(record: RolloutRecord, max_steps: int = 40) -> dict[str, Any]:
    """A compact, label-safe view of one trajectory for the optimizer."""
    steps: list[str] = []
    last_text = ""
    for event in record.events:
        kind = event.get("type")
        if kind == "model":
            last_text = str(event.get("text", ""))[:300]
            calls = ", ".join(f"{c['name']}({json.dumps(c.get('args', {}))[:120]})" for c in event.get("tool_calls", []))
            said = " ".join(str(event.get("text", "")).split())[:STEP_TEXT_CHARS]
            steps.append(
                f"turn {event['turn']}: model -> {calls or 'text reply'} [{event.get('input_tokens', 0)} tokens in]"
                + (f' says "{said}"' if said else "")
            )
        elif kind == "tool":
            result = " ".join(str(event.get("content", "")).split())[:STEP_TEXT_CHARS]
            steps.append(
                f"  tool {event['name']}: {event.get('status')} ({event.get('raw_chars', 0)} chars) modules={event.get('modules')}"
                + (f" -> {result}" if result else "")
            )
        elif kind == "hook":
            steps.append(
                f"  hook {event['hook']} by {event.get('modules')}: {json.dumps({k: event[k] for k in ('stop', 'feedback', 'rewrote_history') if event.get(k)})}"
            )
        elif kind == "stop":
            steps.append(f"stop: {event['reason']}")
    if len(steps) > max_steps:
        steps = [*steps[: max_steps // 2], f"... {len(steps) - max_steps} steps omitted ...", *steps[-max_steps // 2 :]]
    return {
        "case_id": record.case_id,
        "seed": record.seed,
        "harness_version": record.harness_version,
        "passed": record.passed,
        "verifier_reason": record.reason,
        "verifier_detail": record.detail,
        "stop_reason": record.stop_reason,
        "turns": record.turns,
        "tokens": record.total_tokens,
        "submitted": record.submission is not None,
        "last_model_text": last_text,
        "hook_errors": record.hook_errors[:3],
        "steps": steps,
    }


def build_evidence(clusters: list[Cluster], records: list[RolloutRecord], history: list[RolloutRecord]) -> dict[str, Any]:
    """Example failing trajectories per cluster, with a passing run of the same case when one exists (FR-17)."""
    passing: dict[str, RolloutRecord] = {}
    for record in [*history, *records]:
        if record.passed:
            passing.setdefault(record.case_id, record)
    evidence: dict[str, Any] = {}
    for cluster in clusters:
        examples = []
        for case_id in cluster.example_case_ids[:2]:
            failing = next(r for r in records if r.case_id == case_id and not r.passed and _matches(r, cluster))
            entry: dict[str, Any] = {"failing": condense(failing)}
            if case_id in passing:
                entry["passing_run_of_same_case"] = condense(passing[case_id])
            examples.append(entry)
        evidence[cluster.cluster_id] = examples
    return evidence


def _matches(record: RolloutRecord, cluster: Cluster) -> bool:
    return _signature(record) == (cluster.reason, cluster.stop_reason)


def heuristic_label(cluster: Cluster, members: list[RolloutRecord]) -> Cluster:
    """Rule-based labelling: the fallback, and the whole diagnoser in ``heuristic`` mode."""
    label: Label = "model_limit"
    module: str | None = None
    why = "the agent submitted a wrong answer; no tooling, context or stopping failure is visible"
    erroring = [e.get("module") for r in members for e in r.hook_errors if e.get("module") in MODULE_NAMES]
    if erroring:
        label, module = "harness_fault", max(set(erroring), key=erroring.count)
        why = "harness hooks raised errors in these episodes"
    elif cluster.reason == "budget_exceeded":
        label, module, why = "harness_fault", "context", "the runtime budget ran out before a submission; context is not being managed"
    elif cluster.stop_reason == "model_stop":
        label, module, why = "harness_fault", "verify", "the agent stopped without calling the submit tool and the stop hook let it"
    elif cluster.reason == "no_submission" and str(cluster.stop_reason).startswith("harness_stop"):
        label, module, why = (
            "harness_fault",
            "control",
            f"the harness ended the episode ({cluster.stop_reason}) while the agent was still working",
        )
    return cluster.model_copy(update={"label": label, "suspect_module": module, "rationale": why, "labelled_by": "heuristic"})


DIAGNOSER_PROMPT = """\
You diagnose why an AI agent failed tasks, to decide whether its harness can be fixed. \
Harness edits cost real search budget, so label a cluster harness_fault only when the \
evidence shows the harness let a capable agent down.

The agent is driven by a harness of four code modules. The harness never changes the \
model or the task prompt:
- context: decides what conversation history the model sees each turn.
- control: decides when the episode continues or stops (turn limits, loops).
- action: can rewrite tool arguments and tool output.
- verify: can send the agent back to work when it tries to stop.

For each failure cluster decide:
- harness_fault: the agent's reasoning was on track, or the same case passes on another \
try (`solved_elsewhere`), but tooling, context or stopping failed it: it stopped early, \
never submitted, lost earlier results from context, looped on the same call, or drowned \
in raw output. Name the one module best placed to fix it.
- model_limit: tool calls ran cleanly and the needed observations stayed in context, \
yet the agent still reasoned or calculated wrongly. Do not propose a harness fix for that.

Compare what the model said it would do with what it then did: a gap between the two \
points at the harness. When a passing run of the same case exists, compare the two. \
Use `list_runs`, `read_run` and `search_runs` to read full trajectories and check that \
a pattern recurs across cases before you call it a harness fault; `harness_history` \
shows earlier patches. Then call `record_diagnosis` exactly once with one label per cluster.
"""


def llm_label(
    clusters: list[Cluster],
    evidence: dict[str, Any],
    harness: LoadedHarness,
    handle: ModelHandle,
    explorer: TraceExplorer | None = None,
    max_model_calls: int = 10,
) -> tuple[dict[str, ClusterLabel], int]:
    """Ask the optimizer model to label clusters. Returns labels by cluster ID (possibly partial) and tokens used."""
    captured: dict[str, ClusterLabel] = {}

    def record_diagnosis(labels: list[ClusterLabel]) -> str:
        known = {c.cluster_id for c in clusters}
        for label in labels:
            if label.cluster_id in known:
                captured[label.cluster_id] = label
        missing = sorted(known - set(captured))
        return json.dumps({"recorded": sorted(captured), "missing": missing})

    tool = StructuredTool.from_function(
        func=record_diagnosis,
        name="record_diagnosis",
        description="Record one label per failure cluster.",
        args_schema=DiagnosisArgs,
    )
    tools: list[Any] = [tool, *(explorer.tools() if explorer is not None else [])]
    agent = create_agent(
        handle.model,
        tools,
        system_prompt=DIAGNOSER_PROMPT,
        middleware=_limited(max_model_calls, handle),
    )
    request = {
        "clusters": [
            c.model_dump(mode="json", exclude={"label", "suspect_module", "rationale", "labelled_by", "member_case_ids"}) for c in clusters
        ],
        "evidence": evidence,
        "current_harness_modules": {module: harness.source_of(module) for module in MODULE_NAMES},
    }
    with agent_span("diagnoser", provider=handle.provider, request_model=handle.model_id, agent_version=harness.version_id):
        state = agent.invoke(
            {"messages": [HumanMessage(content=json.dumps(request, indent=1))]}, config={"recursion_limit": 6 * max_model_calls + 20}
        )
    return captured, usage_tokens(state["messages"])


def diagnose(
    *,
    records: list[RolloutRecord],
    history: list[RolloutRecord],
    harness: LoadedHarness,
    max_clusters: int,
    mode: str,
    handle: ModelHandle | None,
    explorer: TraceExplorer | None = None,
    max_model_calls: int = 10,
) -> tuple[list[Cluster], dict[str, Any], int]:
    """Cluster and label the failures of one dev evaluation. Returns clusters, evidence and tokens used."""
    passing_cases = {r.case_id for r in [*records, *history] if r.passed}
    clusters = [
        c.model_copy(update={"solved_elsewhere": len(set(c.member_case_ids) & passing_cases)})
        for c in cluster_failures(records, max_clusters)
    ]
    tokens = 0
    if not clusters:
        return [], {}, 0
    evidence = build_evidence(clusters, records, history)
    labels: dict[str, ClusterLabel] = {}
    if mode == "llm" and handle is not None:
        try:
            labels, tokens = llm_label(clusters, evidence, harness, handle, explorer, max_model_calls)
        except Exception as exc:
            from evolve.models import is_config_error, is_infra_error

            if is_config_error(exc) or is_infra_error(exc):
                raise
            log.warning("diagnoser model failed (%s); falling back to rules", type(exc).__name__)
    labelled = []
    for cluster in clusters:
        members = [r for r in records if not r.passed and _matches(r, cluster)]
        chosen = labels.get(cluster.cluster_id)
        if chosen is None or (chosen.label == "harness_fault" and chosen.suspect_module is None):
            fallback = heuristic_label(cluster, members)
            if mode == "llm":
                fallback = fallback.model_copy(update={"labelled_by": "heuristic-fallback"})
            labelled.append(fallback)
        else:
            labelled.append(
                cluster.model_copy(
                    update={
                        "label": chosen.label,
                        "suspect_module": chosen.suspect_module if chosen.label == "harness_fault" else None,
                        "rationale": chosen.rationale,
                        "labelled_by": "optimizer-model",
                    }
                )
            )
    return labelled, evidence, tokens
