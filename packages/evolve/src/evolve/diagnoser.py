"""Diagnoser (F10, FR-15, FR-16, FR-17).

Clustering is deterministic: failed dev rollouts are grouped by verifier reason (and,
for episodes that never submitted, by how they stopped). Labelling each cluster as a
harness fault or a model limit is done by the optimizer model, with a transparent
rule-based fallback. Only harness-fault clusters are handed to the proposer.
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
from harness_core.contract import MODULE_NAMES
from harness_core.middleware import usage_tokens
from harness_core.store import LoadedHarness

log = logging.getLogger(__name__)

Label = Literal["harness_fault", "model_limit"]
NO_SUBMISSION_REASONS = ("no_submission", "budget_exceeded")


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


def _signature(record: RolloutRecord) -> tuple[str, str | None]:
    if record.reason in NO_SUBMISSION_REASONS:
        return record.reason, record.stop_reason[:80]
    return record.reason, None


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
            steps.append(f"turn {event['turn']}: model -> {calls or 'text reply'} [{event.get('input_tokens', 0)} tokens in]")
        elif kind == "tool":
            steps.append(
                f"  tool {event['name']}: {event.get('status')} ({event.get('raw_chars', 0)} chars) modules={event.get('modules')}"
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
You diagnose why an AI agent failed tasks, to decide whether its harness can be fixed.

The agent is driven by a harness of four code modules. The harness never changes the \
model or the task prompt:
- context: decides what conversation history the model sees each turn.
- control: decides when the episode continues or stops (turn limits, loops).
- action: can rewrite tool arguments and tool output.
- verify: can send the agent back to work when it tries to stop.

For each failure cluster decide:
- harness_fault: the agent's reasoning was on track but tooling, context or stopping \
failed it (stopped early, never submitted, lost earlier results, looped, drowned in \
raw output). Name the one module best placed to fix it.
- model_limit: the agent had what it needed and still reasoned or calculated wrongly.

Judge only from the evidence given. When a passing run of the same case is shown, \
compare the two. Call `record_diagnosis` exactly once with one label per cluster.
"""


def llm_label(
    clusters: list[Cluster],
    evidence: dict[str, Any],
    harness: LoadedHarness,
    handle: ModelHandle,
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
    agent = create_agent(
        handle.model,
        [tool],
        system_prompt=DIAGNOSER_PROMPT,
        middleware=_limited(4, handle),
    )
    request = {
        "clusters": [c.model_dump(mode="json", exclude={"label", "suspect_module", "rationale", "labelled_by"}) for c in clusters],
        "evidence": evidence,
        "current_harness_modules": {module: harness.source_of(module) for module in MODULE_NAMES},
    }
    state = agent.invoke({"messages": [HumanMessage(content=json.dumps(request, indent=1))]}, config={"recursion_limit": 40})
    return captured, usage_tokens(state["messages"])


def diagnose(
    *,
    records: list[RolloutRecord],
    history: list[RolloutRecord],
    harness: LoadedHarness,
    max_clusters: int,
    mode: str,
    handle: ModelHandle | None,
) -> tuple[list[Cluster], dict[str, Any], int]:
    """Cluster and label the failures of one dev evaluation. Returns clusters, evidence and tokens used."""
    clusters = cluster_failures(records, max_clusters)
    tokens = 0
    if not clusters:
        return [], {}, 0
    evidence = build_evidence(clusters, records, history)
    labels: dict[str, ClusterLabel] = {}
    if mode == "llm" and handle is not None:
        try:
            labels, tokens = llm_label(clusters, evidence, harness, handle)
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
