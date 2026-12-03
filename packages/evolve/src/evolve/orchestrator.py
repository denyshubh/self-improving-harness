"""Evolution orchestrator (F12, FR-22, FR-23): a LangGraph graph with durable state.

    evaluate -> diagnose -> propose -> validate -> approve -> deploy -> next_round -> evaluate ...

Every node boundary is a SQLite checkpoint, so a crashed run resumes at the node it
was in, and finished rollouts come back from the trace-store cache. ``approve`` is a
human-in-the-loop interrupt: the graph pauses until an operator's decision has been
recorded in the registry. Only dev rollouts feed the diagnoser and only validation
rollouts feed the gate; test splits are never touched here.
"""

import logging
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
from harness_core.spec import assert_no_privilege_growth
from harness_core.store import HarnessRejected

log = logging.getLogger(__name__)

DEV_SPLIT, VALIDATION_SPLIT = "dev", "validation"
MAX_FAILED_ATTEMPTS_PER_SIGNATURE = 2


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


# Nodes receive the state as a plain mapping; EvolveSchema is the checkpointed shape.
EvolveState = dict[str, Any]


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    status: Literal["awaiting_approval", "finished"]
    state: dict[str, Any]
    pending: dict[str, Any] | None = None


def choose_cluster(clusters: list[Cluster], bandit: dict[str, list[int]], scheduler: str, rng: random.Random) -> Cluster | None:
    """Pick the harness-fault cluster to work on (FR-26).

    ``bandit`` uses Thompson sampling: each failure signature keeps a Beta posterior
    over "a patch for this passes the gate", weighted by the cluster's share of
    failures. Signatures that already failed twice are skipped.
    """
    eligible = [
        c
        for c in clusters
        if c.label == "harness_fault" and c.suspect_module and bandit.get(c.signature, [0, 0])[1] < MAX_FAILED_ATTEMPTS_PER_SIGNATURE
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
        return compute_stats(latest.values())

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
        try:
            for split in (DEV_SPLIT, VALIDATION_SPLIT):
                batch = self._rollouts(state, parent, split, f"evolve:{split}")
                spent += batch.new_tokens
                stats = compute_stats(batch.records)
                self.s.registry.record_scores(
                    parent, split, self.s.models.name("task"), stats.model_dump(mode="json"), "orchestrator", state["run_id"]
                )
        except BudgetExhausted as exc:
            self._log(state, "stopped", reason="token_cap", detail=str(exc))
            return {"stop_reason": "token_cap", "search_tokens": state.get("search_tokens", 0) + spent}
        self._log(state, "evaluated", version=parent, tokens=spent, dev=self._stats(parent, DEV_SPLIT).model_dump(mode="json"))
        return {"search_tokens": state.get("search_tokens", 0) + spent}

    def _diagnose(self, state: EvolveState) -> dict[str, Any]:
        parent = state["parent"]
        model_name = self.s.models.name("task")
        records = self._current(self.s.traces.query(harness_version=parent, split=DEV_SPLIT, model=model_name))
        latest = list({(r.case_id, r.seed): r for r in records}.values())
        case_ids = {r.case_id for r in latest}
        history = [r for r in self.s.traces.query(split=DEV_SPLIT, model=model_name) if r.case_id in case_ids and r.passed]
        mode = self._settings.evolution.diagnoser
        clusters, evidence, tokens = diagnose(
            records=latest,
            history=history,
            harness=self.s.harnesses.get(parent),
            max_clusters=self._settings.evolution.max_clusters,
            mode=mode,
            handle=self.s.models.get("optimizer") if mode == "llm" else None,
        )
        bandit = dict(state.get("bandit", {}))
        rng = random.Random(f"{state['run_id']}:{state['round']}")  # noqa: S311 - reproducible scheduling, not security
        target = choose_cluster(clusters, bandit, self._settings.evolution.scheduler, rng)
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
            update["stop_reason"] = "no_harness_fault_cluster" if clusters else "no_failures"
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
            blocked_literals=self.s.taskpack.blocked_literals(DEV_SPLIT),
            blocked_patterns=tuple(getattr(self.s.taskpack, "blocked_patterns", ())),
            submit_tool_name=self.s.taskpack.submit_tool_name,
            handle=self.s.models.get("optimizer"),
            max_attempts=self._settings.evolution.proposer_attempts,
            max_model_calls=self._settings.evolution.proposer_max_model_calls,
            prior_attempts=self._prior_attempts(parent.version_id),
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
        }
        self._log(state, "proposed", **candidate, diff=proposal.report.diff)
        return {"candidate": candidate, "search_tokens": spent}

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
        """Run the candidate on validation and apply the promotion gate (FR-12)."""
        candidate, run_id = dict(state["candidate"] or {}), state["run_id"]
        version, parent = candidate["version"], state["parent"]
        try:
            batch = self._rollouts(state, version, VALIDATION_SPLIT, "evolve:candidate-validation")
        except BudgetExhausted as exc:
            self._log(state, "stopped", reason="token_cap", detail=str(exc))
            return {"stop_reason": "token_cap"}
        stats, parent_stats = compute_stats(batch.records), self._stats(parent, VALIDATION_SPLIT)
        model_name = self.s.models.name("task")
        self.s.registry.record_scores(version, VALIDATION_SPLIT, model_name, stats.model_dump(mode="json"), "orchestrator", run_id)
        filename = candidate["filename"]
        old = self.s.harnesses.get(parent).sources[filename]
        new = self.s.harnesses.get(version).sources[filename]
        executed = {line for record in batch.records for line in record.executed_lines.get(filename, [])}
        policy = GatePolicy(
            max_mean_tokens_per_case=self._settings.gate.max_mean_tokens_per_case,
            min_improvement=self._settings.gate.min_improvement,
        )
        decision = evaluate_gate(
            candidate=stats,
            parent=parent_stats,
            changed_lines=changed_executable_lines(old, new),
            executed_lines=executed,
            policy=policy,
        )
        gate = {
            **decision.model_dump(mode="json"),
            "candidate": stats.model_dump(mode="json"),
            "parent": parent_stats.model_dump(mode="json"),
            "policy": policy.model_dump(),
        }
        self.s.registry.record_gate(version, gate, "gate", run_id)
        candidate["gate_passed"] = decision.passed
        update: dict[str, Any] = {"candidate": candidate, "search_tokens": state.get("search_tokens", 0) + batch.new_tokens}
        self._log(state, "gated", version=version, passed=decision.passed, failed_checks=list(decision.failed), tokens=batch.new_tokens,
                  pass_rate=stats.pass_rate, parent_pass_rate=parent_stats.pass_rate)  # fmt: skip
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

    def _build(self) -> StateGraph:
        graph = StateGraph(EvolveSchema)
        for name, node in (
            ("evaluate", self._evaluate), ("diagnose", self._diagnose), ("propose", self._propose),
            ("validate", self._validate), ("approve", self._approve), ("deploy", self._deploy),
            ("next_round", self._next_round), ("finish", self._finish),
        ):  # fmt: skip
            graph.add_node(name, cast(Any, node))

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
            "run_id": run_id, "round": 0, "parent": parent, "search_tokens": 0, "bandit": {}, "promoted": [],
            "stop_reason": None, "auto_approver": auto_approver, "candidate": None, "decision": None, "target": None,
            "limits": self._configured_limits(),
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
