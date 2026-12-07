"""Evolution orchestrator (F12, FR-22, FR-23): a LangGraph graph with durable state.

    evaluate -> diagnose -> propose -> validate -> approve -> deploy -> next_round -> evaluate ...

Every node boundary is a SQLite checkpoint, so a crashed run resumes at the node it
was in, and finished rollouts come back from the trace-store cache. ``approve`` is a
human-in-the-loop interrupt: the graph pauses until an operator's decision has been
recorded in the registry. Only dev rollouts feed the diagnoser and the proposer; the gate
reads validation, then dev; test splits are never touched here.

The gate's token budget is the paper's B_tok: fixed once per run, relative to the
lineage's seed harness as measured on validation, so a promoted harness may not buy
accuracy with cost.
"""

import logging
import math
import random
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from controlplane.gate import GatePolicy, changed_executable_lines, evaluate_gate
from controlplane.metrics import SplitStats, compute_stats
from controlplane.registry import RegistryError
from controlplane.traces import RolloutRecord
from evolve.diagnoser import Cluster, diagnose
from evolve.patch_checks import diff_budget
from evolve.proposer import propose
from evolve.runner import BudgetExhausted, RolloutRequest
from evolve.services import Services, run_metadata
from evolve.trace_tools import TraceExplorer
from harness_core.spec import assert_no_privilege_growth
from harness_core.store import HarnessRejected
from harness_core.taskpack import guarded_flags, split_roles
from harness_core.telemetry import ATTR_ROUND, ATTR_RUN_ID, ATTR_STAGE, internal_span, record_gate_decision

log = logging.getLogger(__name__)

MAX_FAILED_ATTEMPTS_PER_SIGNATURE = 2
MAX_LINEAGE_ENTRIES = 5


class EvolveSchema(TypedDict, total=False):
    run_id: str
    round: int
    parent: str
    search_tokens: int
    clusters: list[dict[str, Any]]
    target: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    candidate: dict[str, Any] | None
    decision: dict[str, Any] | None
    bandit: dict[str, list[int]]
    promoted: list[str]
    stop_reason: str | None
    auto_approver: str | None
    limits: dict[str, int]
    token_budget: dict[str, Any] | None


# Nodes receive the state as a plain mapping; EvolveSchema is the checkpointed shape.
EvolveState = dict[str, Any]


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    status: Literal["awaiting_approval", "finished"]
    state: dict[str, Any]
    pending: dict[str, Any] | None = None


def recurring(cluster: Cluster, min_cases: int) -> bool:
    """A cluster spans enough distinct cases to be a recurring failure, not a one-off slip.

    Clusters from before ``n_cases`` was recorded count their example cases.
    """
    return (cluster.n_cases or len(cluster.example_case_ids)) >= min_cases


def choose_cluster(
    clusters: list[Cluster], bandit: dict[str, list[int]], scheduler: str, rng: random.Random, min_cases: int = 1
) -> Cluster | None:
    """Pick the harness-fault cluster to work on (FR-26).

    Only recurring harness-fault clusters are eligible. ``bandit`` uses Thompson
    sampling: each failure signature keeps a Beta posterior over "a patch for this passes
    the gate", weighted by the cluster's share of failures. Signatures that already
    failed twice are skipped.
    """
    eligible = [
        c
        for c in clusters
        if c.label == "harness_fault"
        and c.suspect_module
        and recurring(c, min_cases)
        and bandit.get(c.signature, [0, 0])[1] < MAX_FAILED_ATTEMPTS_PER_SIGNATURE
    ]
    if not eligible:
        return None
    if scheduler == "largest":
        return max(eligible, key=lambda c: (c.share, c.cluster_id))

    def score(cluster: Cluster) -> float:
        wins, losses = bandit.get(cluster.signature, [0, 0])
        return rng.betavariate(1 + wins, 1 + losses) * cluster.share

    return max(eligible, key=score)


class EvolutionOrchestrator:
    def __init__(self, services: Services) -> None:
        self.s = services
        self._settings = services.settings
        services.settings.checkpoints_db.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(services.settings.checkpoints_db, check_same_thread=False)
        self._graph = self._build().compile(checkpointer=SqliteSaver(self._connection))
        self._limits = self._configured_limits()
        roles = split_roles(services.taskpack)
        self._dev, self._validation = roles.dev, roles.validation

    def close(self) -> None:
        self._connection.close()

    # ---- helpers ------------------------------------------------------------------

    def _configured_limits(self) -> dict[str, int]:
        return {
            "max_rounds": self._settings.evolution.max_rounds,
            "n_seeds": self._settings.runner.n_seeds,
            "search_token_budget": self._settings.evolution.search_token_budget,
        }

    def _seeds(self) -> tuple[int, ...]:
        return tuple(range(self._limits["n_seeds"]))

    def _log(self, state: EvolveState, stage: str, **payload: Any) -> None:
        self.s.registry.log_run_event(state["run_id"], stage, {"round": state.get("round", 0), **payload})

    def _rollouts(self, state: EvolveState, version: str, split: str, purpose: str):
        return self.s.runner.run(
            RolloutRequest(run_id=state["run_id"], purpose=purpose, harness_version=version, split=split, seeds=self._seeds())
        )

    def _stats(self, version: str, split: str) -> SplitStats:
        records = self.s.traces.query(harness_version=version, split=split, model=self.s.models.name("task"))
        latest = {(r.case_id, r.seed): r for r in self._current(records) if not r.prompt_addendum}
        return compute_stats(self.s.runner.annotate(r) for r in latest.values())

    def _lineage(self, version: str) -> list[Any]:
        """Registry views from ``version`` back to the root of its lineage, newest first."""
        chain, seen = [], set()
        current: str | None = version
        while current is not None and current not in seen:
            seen.add(current)
            view = self.s.registry.get_version(current)
            if view is None:
                break
            chain.append(view)
            current = view.parent_id
        return chain

    def _lineage_brief(self, version: str) -> list[dict[str, Any]]:
        """Accepted patches behind ``version``: what was changed and why, oldest first."""
        entries = []
        for view in self._lineage(version):
            if not view.module:  # the seed
                continue
            diagnosis = view.diagnosis or {}
            entries.append(
                {
                    "version": view.version_id,
                    "module": view.module,
                    "diagnosis": diagnosis.get("signature"),
                    "summary": str(diagnosis.get("proposer_summary", ""))[:600],
                    "diff": view.diff[:4_000],
                }
            )
        return list(reversed(entries[:MAX_LINEAGE_ENTRIES]))

    def _dev_records(self, version: str) -> tuple[list[RolloutRecord], list[RolloutRecord]]:
        """Latest dev rollouts of ``version`` and passing dev rollouts of the same cases under any version."""
        model_name = self.s.models.name("task")
        records = self._current(self.s.traces.query(harness_version=version, split=self._dev, model=model_name))
        latest = list({(r.case_id, r.seed): r for r in records if not r.prompt_addendum}.values())
        case_ids = {r.case_id for r in latest}
        history = [
            r
            for r in self.s.traces.query(split=self._dev, model=model_name)
            if r.case_id in case_ids and r.passed and r.harness_version != version and not r.prompt_addendum
        ]
        return latest, history

    def _explorer(self, version: str) -> TraceExplorer:
        latest, history = self._dev_records(version)
        return TraceExplorer([*latest, *history], version, self._lineage_brief(version))

    def _token_budget(self, state: EvolveState) -> tuple[dict[str, Any], int]:
        """The run's token budget (B_tok) and tokens spent measuring it. Fixed once per run."""
        if state.get("token_budget"):
            return dict(state["token_budget"]), 0
        absolute = self._settings.gate.max_mean_tokens_per_case
        ratio = self._settings.gate.max_tokens_ratio_to_seed
        if ratio is None:
            return {"value": absolute, "basis": "absolute ceiling"}, 0
        root = self._lineage(state["parent"])[-1].version_id
        batch = self._rollouts(state, root, self._validation, f"evolve:{self._validation}")
        seed_tokens = compute_stats(batch.records).tokens_per_case
        relative = math.ceil(ratio * seed_tokens)
        value = min(absolute, relative) if relative > 0 else absolute
        basis = f"min(ceiling {absolute}, {ratio:g} x seed {root} at {seed_tokens:.0f} per case on {self._validation})"
        return {"value": value, "basis": basis, "seed_version": root, "seed_tokens_per_case": seed_tokens}, batch.new_tokens

    def _current(self, records: list[RolloutRecord]) -> list[RolloutRecord]:
        """Rollouts for this run's seeds on the dataset in use; older datasets' rows are ignored."""
        dataset = str(self.s.taskpack.dataset_manifest().get("dataset_hash", ""))
        return [r for r in records if r.seed in self._seeds() and r.dataset_hash == dataset]

    def _budget_left(self, state: EvolveState) -> bool:
        return state.get("search_tokens", 0) < self._limits["search_token_budget"]

    # ---- nodes --------------------------------------------------------------------

    def _evaluate(self, state: EvolveState) -> dict[str, Any]:
        """Score the current parent on dev and validation (cached after the first time)."""
        parent, spent = state["parent"], 0
        update: dict[str, Any] = {}
        try:
            for split in (self._dev, self._validation):
                batch = self._rollouts(state, parent, split, f"evolve:{split}")
                spent += batch.new_tokens
                stats = compute_stats(batch.records)
                self.s.registry.record_scores(
                    parent, split, self.s.models.name("task"), stats.model_dump(mode="json"), "orchestrator", state["run_id"]
                )
            if not state.get("token_budget"):
                budget, measured = self._token_budget(state)
                spent += measured
                update["token_budget"] = budget
                self._log(state, "token_budget", **budget)
        except BudgetExhausted as exc:
            self._log(state, "stopped", reason="token_cap", detail=str(exc))
            return {"stop_reason": "token_cap", "search_tokens": state.get("search_tokens", 0) + spent}
        self._log(state, "evaluated", version=parent, tokens=spent, dev=self._stats(parent, self._dev).model_dump(mode="json"))
        return {**update, "search_tokens": state.get("search_tokens", 0) + spent}

    def _diagnose(self, state: EvolveState) -> dict[str, Any]:
        parent = state["parent"]
        latest, history = self._dev_records(parent)
        evolution = self._settings.evolution
        mode = evolution.diagnoser
        clusters, evidence, tokens = diagnose(
            records=latest,
            history=history,
            harness=self.s.harnesses.get(parent),
            max_clusters=evolution.max_clusters,
            mode=mode,
            handle=self.s.models.get("optimizer") if mode == "llm" else None,
            explorer=TraceExplorer([*latest, *history], parent, self._lineage_brief(parent)) if mode == "llm" else None,
            max_model_calls=evolution.diagnoser_max_model_calls,
        )
        bandit = dict(state.get("bandit", {}))
        rng = random.Random(f"{state['run_id']}:{state['round']}")  # noqa: S311 - reproducible scheduling, not security
        target = choose_cluster(clusters, bandit, evolution.scheduler, rng, evolution.min_cluster_cases)
        dumped = [c.model_dump(mode="json") for c in clusters]
        self._log(state, "diagnosed", clusters=dumped, target=target.cluster_id if target else None, tokens=tokens)
        update: dict[str, Any] = {
            "clusters": dumped,
            "target": target.model_dump(mode="json") if target else None,
            "evidence": evidence.get(target.cluster_id, []) if target else [],
            "search_tokens": state.get("search_tokens", 0) + tokens,
            "candidate": None,
            "decision": None,
        }
        if target is None:
            faults = [c for c in clusters if c.label == "harness_fault" and c.suspect_module]
            if not clusters:
                update["stop_reason"] = "no_failures"
            elif faults and not any(recurring(c, evolution.min_cluster_cases) for c in faults):
                update["stop_reason"] = "no_recurring_harness_fault_cluster"
            else:
                update["stop_reason"] = "no_harness_fault_cluster"
        return update

    def _propose(self, state: EvolveState) -> dict[str, Any]:
        """Get a one-module patch and run every pre-rollout check on it (FR-18..FR-21)."""
        parent = self.s.harnesses.get(state["parent"])
        cluster = Cluster.model_validate(state["target"])
        budget = diff_budget(state["round"], self._settings.evolution)
        proposal = propose(
            harness=parent,
            cluster=cluster,
            evidence=state.get("evidence", []),
            budget=budget,
            blocked_literals=self.s.taskpack.blocked_literals(self._dev),
            blocked_patterns=tuple(getattr(self.s.taskpack, "blocked_patterns", ())),
            submit_tool_name=self.s.taskpack.submit_tool_name,
            handle=self.s.models.get("optimizer"),
            max_attempts=self._settings.evolution.proposer_attempts,
            max_model_calls=self._settings.evolution.proposer_max_model_calls,
            prior_attempts=self._prior_attempts(parent.version_id),
            explorer=self._explorer(parent.version_id),
            lineage=self._lineage_brief(parent.version_id),
        )
        spent = state.get("search_tokens", 0) + proposal.tokens
        base = {
            "module": proposal.module,
            "budget": budget,
            "changed_lines": proposal.report.changed_lines,
            "tokens": proposal.tokens,
            "attempts": proposal.attempts,
        }
        if not proposal.ok:
            self._log(state, "proposal_rejected", **base, issues=proposal.report.issues, diff=proposal.report.diff[:20_000])
            return {"candidate": None, "search_tokens": spent, "bandit": self._bandit(state, cluster.signature, won=False)}
        child_spec = parent.spec.child(parent.version_id)
        try:
            assert_no_privilege_growth(child_spec, parent.spec)
            child = self.s.harnesses.put(child_spec, {**parent.sources, proposal.filename: proposal.new_source})
        except (HarnessRejected, ValueError) as exc:
            self._log(state, "proposal_rejected", **base, issues=[str(exc)])
            return {"candidate": None, "search_tokens": spent, "bandit": self._bandit(state, cluster.signature, won=False)}
        known = self.s.registry.get_version(child.version_id)
        if known is not None and known.status != "candidate":
            # The same patch was already decided (content-addressed IDs make this exact).
            self._log(state, "proposal_rejected", **base, issues=[f"identical to {child.version_id}, which is already {known.status}"])
            return {"candidate": None, "search_tokens": spent, "bandit": self._bandit(state, cluster.signature, won=False)}
        self.s.registry.register_version(
            child.version_id,
            parent_id=parent.version_id,
            module=proposal.module,
            diff=proposal.report.diff,
            diagnosis={**cluster.model_dump(mode="json"), "proposer_summary": proposal.summary},
            actor="proposer",
            run_id=state["run_id"],
        )
        candidate = {
            **base,
            "version": child.version_id,
            "filename": proposal.filename,
            "signature": cluster.signature,
            "summary": proposal.summary,
            "target_case_ids": list(cluster.member_case_ids or cluster.example_case_ids),
        }
        self._log(state, "proposed", **candidate, diff=proposal.report.diff)
        return {"candidate": candidate, "search_tokens": spent}

    def _bandit_history(self, parent_id: str) -> dict[str, list[int]]:
        """Scheduler state carried over from earlier runs on the same parent.

        Each decided proposer patch on this parent counts as a win (promoted) or a loss
        (rejected) for the failure signature it was written for, so a new run does not
        start blind and re-spend on a signature that already failed. Baseline and ablation
        versions do not count.
        """
        bandit: dict[str, list[int]] = {}
        for view in self.s.registry.versions():
            diagnosis = view.diagnosis or {}
            signature = diagnosis.get("signature")
            if view.parent_id != parent_id or not signature or "baseline" in diagnosis or "ablation_of" in diagnosis:
                continue
            if view.status in ("promoted", "rolled_back"):
                bandit.setdefault(signature, [0, 0])[0] += 1
            elif view.status == "rejected":
                bandit.setdefault(signature, [0, 0])[1] += 1
        return bandit

    def _prior_attempts(self, parent_id: str, limit: int = 3) -> list[dict[str, Any]]:
        """Earlier gate-rejected children of this parent, as aggregate gate results only.

        The proposer learns which checks a patch failed and by how much. It never sees
        validation trajectories or cases: validation exists to gate, not to tune against.
        """
        attempts = []
        for view in self.s.registry.versions():
            if view.parent_id != parent_id or view.status != "rejected" or not view.gate:
                continue
            failed = [c for c in view.gate.get("checks", []) if not c["passed"]]
            if failed:
                attempts.append({"module": view.module, "diff": view.diff[:6_000], "failed_gate_checks": failed})
        return attempts[-limit:]

    def _bandit(self, state: EvolveState, signature: str, *, won: bool) -> dict[str, list[int]]:
        bandit = {key: list(value) for key, value in state.get("bandit", {}).items()}
        wins, losses = bandit.get(signature, [0, 0])
        bandit[signature] = [wins + int(won), losses + int(not won)]
        return bandit

    def _validate(self, state: EvolveState) -> dict[str, Any]:
        """Apply the promotion gate (FR-12) in two stages.

        Stage one runs the candidate on validation. Only if every validation check passes
        does stage two run it on dev, for the dev non-regression check and for proof that
        the changed lines ran on the cases of the cluster the patch was written for.
        """
        candidate, run_id = dict(state["candidate"] or {}), state["run_id"]
        version, parent = candidate["version"], state["parent"]
        model_name = self.s.models.name("task")
        spent = 0
        try:
            budget, measured = self._token_budget(state)
            spent += measured
            batch = self._rollouts(state, version, self._validation, "evolve:candidate-validation")
            spent += batch.new_tokens
        except BudgetExhausted as exc:
            self._log(state, "stopped", reason="token_cap", detail=str(exc))
            return {"stop_reason": "token_cap", "search_tokens": state.get("search_tokens", 0) + spent}
        records = [self.s.runner.annotate(r) for r in batch.records]
        stats, parent_stats = compute_stats(records), self._stats(parent, self._validation)
        self.s.registry.record_scores(version, self._validation, model_name, stats.model_dump(mode="json"), "orchestrator", run_id)
        filename = candidate["filename"]
        old = self.s.harnesses.get(parent).sources[filename]
        new = self.s.harnesses.get(version).sources[filename]
        changed = changed_executable_lines(old, new)
        executed = {line for record in records for line in record.executed_lines.get(filename, [])}
        policy = GatePolicy(
            max_mean_tokens_per_case=int(budget["value"]),
            min_improvement=self._settings.gate.min_improvement,
            guarded_flags=guarded_flags(self.s.taskpack),
            budget_basis=str(budget.get("basis", "")),
        )
        with internal_span("promotion gate", {ATTR_RUN_ID: run_id, "harness.gate.stage": self._validation}):
            decision = evaluate_gate(candidate=stats, parent=parent_stats, changed_lines=changed, executed_lines=executed, policy=policy)
        dev_stats: SplitStats | None = None
        if decision.passed and self._settings.gate.check_dev:
            try:
                dev_batch = self._rollouts(state, version, self._dev, "evolve:candidate-dev")
                spent += dev_batch.new_tokens
            except BudgetExhausted as exc:
                self._log(state, "stopped", reason="token_cap", detail=str(exc))
                return {"stop_reason": "token_cap", "search_tokens": state.get("search_tokens", 0) + spent}
            dev_records = [self.s.runner.annotate(r) for r in dev_batch.records]
            dev_stats = compute_stats(dev_records)
            self.s.registry.record_scores(version, self._dev, model_name, dev_stats.model_dump(mode="json"), "orchestrator", run_id)
            targets = set(candidate.get("target_case_ids") or [])
            target_executed = (
                {line for r in dev_records if r.case_id in targets for line in r.executed_lines.get(filename, [])} if targets else None
            )
            with internal_span("promotion gate", {ATTR_RUN_ID: run_id, "harness.gate.stage": self._dev}):
                decision = evaluate_gate(
                    candidate=stats, parent=parent_stats, changed_lines=changed, executed_lines=executed, policy=policy,
                    dev_candidate=dev_stats, dev_parent=self._stats(parent, self._dev), target_executed_lines=target_executed,
                )  # fmt: skip
        gate = {
            **decision.model_dump(mode="json"),
            "candidate": stats.model_dump(mode="json"),
            "parent": parent_stats.model_dump(mode="json"),
            "candidate_dev": dev_stats.model_dump(mode="json") if dev_stats is not None else None,
            "policy": policy.model_dump(),
            "stages": ["validation", "dev"] if dev_stats is not None else ["validation"],
        }
        self.s.registry.record_gate(version, gate, "gate", run_id)
        record_gate_decision(passed=decision.passed, failed_checks=decision.failed)
        candidate["gate_passed"] = decision.passed
        update: dict[str, Any] = {"candidate": candidate, "search_tokens": state.get("search_tokens", 0) + spent}
        if not state.get("token_budget"):
            update["token_budget"] = budget
        self._log(state, "gated", version=version, passed=decision.passed, failed_checks=list(decision.failed), tokens=spent,
                  pass_rate=stats.pass_rate, parent_pass_rate=parent_stats.pass_rate,
                  dev_pass_rate=dev_stats.pass_rate if dev_stats is not None else None)  # fmt: skip
        if not decision.passed:
            self.s.registry.reject(version, "gate", "failed the promotion gate", {"failed_checks": list(decision.failed)}, run_id)
            update["bandit"] = self._bandit(state, candidate["signature"], won=False)
        return update

    def _approve(self, state: EvolveState) -> dict[str, Any]:
        """Pause for a human decision (FR-23). The registry, not the resume payload, is the authority."""
        candidate, run_id = state["candidate"] or {}, state["run_id"]
        version = candidate["version"]
        view = self.s.registry.get_version(version)
        evidence = {
            "gate": view.gate if view else None,
            "diff": view.diff if view else "",
            "module": candidate.get("module"),
            "parent": state["parent"],
        }
        self.s.registry.request_approval(run_id, version, evidence, "orchestrator")
        approval = self.s.registry.approval(run_id, version)
        if approval is not None and approval.decision is None and state.get("auto_approver"):
            approval = self.s.registry.decide_approval(
                run_id, version, "approve", str(state["auto_approver"]), "auto-approved by run configuration"
            )
        if approval is None or approval.decision is None:
            self._log(state, "awaiting_approval", version=version)
            interrupt({"run_id": run_id, "version": version, "module": candidate.get("module")})
            approval = self.s.registry.approval(run_id, version)
        if approval is None or approval.decision is None:
            raise RegistryError("resumed without a recorded approval decision")
        return {"decision": {"decision": approval.decision, "approver": approval.approver, "comment": approval.comment}}

    def _deploy(self, state: EvolveState) -> dict[str, Any]:
        candidate, decision, run_id = state["candidate"] or {}, state["decision"] or {}, state["run_id"]
        version, approver = candidate["version"], str(decision.get("approver"))
        if decision.get("decision") == "approve":
            view = self.s.registry.get_version(version)
            self.s.registry.promote(version, approver, {"gate": view.gate if view else None, "run_id": run_id}, run_id)
            self._log(state, "promoted", version=version, approver=approver)
            return {
                "parent": version,
                "promoted": [*state.get("promoted", []), version],
                "bandit": self._bandit(state, candidate["signature"], won=True),
            }
        view = self.s.registry.get_version(version)
        if view is not None and view.status == "candidate":
            self.s.registry.reject(version, approver, "rejected by the approver", {"comment": decision.get("comment", "")}, run_id)
        self._log(state, "rejected_by_approver", version=version, approver=approver)
        return {"bandit": self._bandit(state, candidate["signature"], won=False)}

    def _next_round(self, state: EvolveState) -> dict[str, Any]:
        round_index = state["round"] + 1
        update: dict[str, Any] = {"round": round_index, "candidate": None, "decision": None, "target": None}
        if self._close_requested(state["run_id"]):
            update["stop_reason"] = "closed"
        elif round_index >= self._limits["max_rounds"]:
            update["stop_reason"] = "max_rounds"
        elif not self._budget_left(state):
            update["stop_reason"] = "search_budget_spent"
        return update

    def _close_requested(self, run_id: str) -> bool:
        return any(event["stage"] == "close_requested" for event in self.s.registry.run_events(run_id))

    def _finish(self, state: EvolveState) -> dict[str, Any]:
        self._log(
            state,
            "finished",
            stop_reason=state.get("stop_reason"),
            final_version=state["parent"],
            promoted=state.get("promoted", []),
            search_tokens=state.get("search_tokens", 0),
            trace_head=self.s.traces.head(),
            registry_head=self.s.registry.head(),
        )
        return {}

    # ---- graph --------------------------------------------------------------------

    @staticmethod
    def _traced(stage: str, node: Any) -> Any:
        """Wrap a graph node in an ``evolve {stage}`` span (OpenTelemetry, INTERNAL)."""

        def run(state: EvolveState) -> dict[str, Any]:
            attrs = {ATTR_STAGE: stage, ATTR_RUN_ID: state.get("run_id"), ATTR_ROUND: state.get("round")}
            with internal_span(f"evolve {stage}", attrs) as span:
                update = node(state)
                if update.get("stop_reason"):
                    span.set_attribute("harness.evolve.stop_reason", str(update["stop_reason"]))
                return update

        return run

    def _build(self) -> StateGraph:
        graph = StateGraph(EvolveSchema)
        for name, node in (
            ("evaluate", self._evaluate), ("diagnose", self._diagnose), ("propose", self._propose),
            ("validate", self._validate), ("approve", self._approve), ("deploy", self._deploy),
            ("next_round", self._next_round), ("finish", self._finish),
        ):  # fmt: skip
            graph.add_node(name, cast(Any, self._traced(name, node)))

        def stopped(then: str):
            return lambda state: "finish" if state.get("stop_reason") else then

        graph.add_edge(START, "evaluate")
        graph.add_conditional_edges("evaluate", stopped("diagnose"), ["finish", "diagnose"])
        graph.add_conditional_edges("diagnose", stopped("propose"), ["finish", "propose"])
        graph.add_conditional_edges("propose", lambda s: "validate" if s.get("candidate") else "next_round", ["validate", "next_round"])
        graph.add_conditional_edges(
            "validate",
            lambda s: "finish" if s.get("stop_reason") else ("approve" if (s.get("candidate") or {}).get("gate_passed") else "next_round"),
            ["finish", "approve", "next_round"],
        )
        graph.add_edge("approve", "deploy")
        graph.add_edge("deploy", "next_round")
        graph.add_conditional_edges("next_round", stopped("evaluate"), ["finish", "evaluate"])
        graph.add_edge("finish", END)
        return graph

    # ---- public API ---------------------------------------------------------------

    @staticmethod
    def _config(run_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": run_id}, "recursion_limit": 1_000}

    def _outcome(self, run_id: str) -> RunOutcome:
        snapshot = self._graph.get_state(self._config(run_id))
        state = dict(snapshot.values)
        if snapshot.next:
            pending = next((i.value for task in snapshot.tasks for i in task.interrupts), None)
            return RunOutcome(run_id, "awaiting_approval", state, pending)
        return RunOutcome(run_id, "finished", state)

    def start(self, *, parent: str | None = None, run_id: str | None = None, auto_approver: str | None = None) -> RunOutcome:
        """Start a new run from the current default harness (or ``parent``)."""
        parent = parent or self.s.registry.default_version()
        if parent is None:
            raise RegistryError("no default harness to evolve from")
        run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        initial: EvolveState = {
            "run_id": run_id, "round": 0, "parent": parent, "search_tokens": 0, "bandit": self._bandit_history(parent), "promoted": [],
            "stop_reason": None, "auto_approver": auto_approver, "candidate": None, "decision": None, "target": None,
            "limits": self._configured_limits(), "token_budget": None,
        }  # fmt: skip
        # Limits are fixed here, for the life of the run. Resuming under a different
        # configuration cannot widen the rounds, seeds or search budget it was started with.
        self._limits = dict(initial["limits"])
        metadata = {**run_metadata(self.s, parent), "limits": self._limits}
        self.s.registry.log_run_event(run_id, "started", {"round": 0, "parent": parent, "metadata": metadata})
        self._graph.invoke(initial, self._config(run_id))
        return self._outcome(run_id)

    def resume(self, run_id: str) -> RunOutcome:
        """Continue a run after a crash, or after an approval decision was recorded."""
        snapshot = self._graph.get_state(self._config(run_id))
        if not snapshot.values:
            raise RegistryError(f"unknown run {run_id}")
        if not snapshot.next:
            return self._outcome(run_id)
        # Use the limits the run was started with. A run from before limits were saved has
        # none, so it may only finish the round it is in: it must never pick up whatever
        # the current configuration happens to allow.
        saved = snapshot.values.get("limits")
        legacy = {"max_rounds": int(snapshot.values.get("round", 0)) + 1}
        self._limits = {**self._configured_limits(), **(saved or legacy)}
        pending = next((i.value for task in snapshot.tasks for i in task.interrupts), None)
        if pending is not None:
            approval = self.s.registry.approval(run_id, pending["version"])
            if approval is None or approval.decision is None:
                return self._outcome(run_id)  # still waiting for a human
        self._graph.invoke(Command(resume=True) if pending is not None else None, self._config(run_id))
        return self._outcome(run_id)

    def decide(self, run_id: str, decision: Literal["approve", "reject"], approver: str, comment: str = "") -> RunOutcome:
        """Record a human decision for the pending candidate, then continue the run."""
        outcome = self._outcome(run_id)
        if outcome.status != "awaiting_approval" or not outcome.pending:
            raise RegistryError(f"run {run_id} is not waiting for approval")
        self.s.registry.decide_approval(run_id, outcome.pending["version"], decision, approver, comment)
        return self.resume(run_id)

    def close_run(self, run_id: str, actor: str, reason: str = "") -> RunOutcome:
        """Mark a run as closed: it stops at the end of its current round and starts no new one.

        A pending approval can still be decided; the decision is applied and the run ends.
        """
        if not self._graph.get_state(self._config(run_id)).values:
            raise RegistryError(f"unknown run {run_id}")
        if not self._close_requested(run_id):
            self.s.registry.log_run_event(run_id, "close_requested", {"reason": reason}, actor)
        return self._outcome(run_id)

    def status(self, run_id: str) -> RunOutcome:
        return self._outcome(run_id)


def with_orchestrator(services: Services):
    """Context manager that closes the checkpoint connection."""
    return closing(EvolutionOrchestrator(services))
