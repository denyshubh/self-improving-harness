"""Behaviour the paper's method requires beyond the v1 build (ADR-0017).

Seed-relative token budget, the two-stage gate (dev non-regression and execution on the
targeted cluster), recurring-cluster support, full-trajectory search for the optimizer,
the one-shot ungated rewrite, task-pack process flags and pack-defined split roles.
"""

import json
import random

import pytest
from langchain_core.messages import AIMessage

from controlplane.gate import GatePolicy, evaluate_gate
from controlplane.metrics import SplitStats, compute_stats
from evolve.config import Settings
from evolve.diagnoser import Cluster, diagnose
from evolve.models import ConfigError, ModelFactory, ModelHandle
from evolve.orchestrator import EvolutionOrchestrator, choose_cluster
from evolve.proposer import RewriteWorkspace, propose, rewrite_harness
from evolve.services import check_taskpack, open_services
from evolve.trace_tools import MAX_RESPONSE_CHARS, TraceExplorer
from harness_core.taskpack import Case, SplitRoles, split_roles
from recon_taskpack.pack import ReconTaskPack
from tests.conftest import make_settings
from tests.helpers import ScriptedModel, call
from tests.test_controlplane import rollout


def _stats(pass_rate=0.5, tokens=1000.0, flags=None) -> SplitStats:
    return SplitStats.empty().model_copy(
        update={"pass_rate": pass_rate, "tokens_per_case": tokens, "n_cases": 40, "n_seeds": 3, "flag_rates": flags or {}}
    )


# ---- gate ------------------------------------------------------------------------------


def test_gate_dev_stage_requires_dev_non_regression_and_execution_on_the_target():
    policy = GatePolicy(max_mean_tokens_per_case=5000)
    common = {"candidate": _stats(0.6), "parent": _stats(0.5), "changed_lines": {3, 4}, "executed_lines": {3}, "policy": policy}
    validation_only = evaluate_gate(**common)
    assert validation_only.passed
    assert "dev_not_regressed" not in {c.name for c in validation_only.checks}, "dev checks join only in stage two"

    good = evaluate_gate(**common, dev_candidate=_stats(0.55), dev_parent=_stats(0.5), target_executed_lines={4})
    assert good.passed
    assert {"dev_not_regressed", "changed_lines_executed_on_target"} <= {c.name for c in good.checks}

    dev_drop = evaluate_gate(**common, dev_candidate=_stats(0.45), dev_parent=_stats(0.5), target_executed_lines={4})
    assert dev_drop.failed == ("dev_not_regressed",)
    off_target = evaluate_gate(**common, dev_candidate=_stats(0.5), dev_parent=_stats(0.5), target_executed_lines={9})
    assert off_target.failed == ("changed_lines_executed_on_target",)


def test_gate_guards_task_pack_flags_and_records_the_budget_basis():
    policy = GatePolicy(max_mean_tokens_per_case=1000, guarded_flags=("unverified",), budget_basis="1 x seed at 1000 per case")
    worse = evaluate_gate(
        candidate=_stats(0.6, flags={"unverified": 0.2}), parent=_stats(0.5, flags={"unverified": 0.1}),
        changed_lines={1}, executed_lines={1}, policy=policy,
    )  # fmt: skip
    assert worse.failed == ("unverified_not_increased",)
    over = evaluate_gate(candidate=_stats(0.6, tokens=1001), parent=_stats(0.5), changed_lines={1}, executed_lines={1}, policy=policy)
    budget = next(c for c in over.checks if c.name == "tokens_within_budget")
    assert not budget.passed
    assert "1 x seed" in budget.detail


def test_seed_relative_token_budget_rejects_a_patch_that_buys_accuracy_with_cost(settings):
    """The paper's B_tok: with the 1.0 default, a candidate costing more per case than the seed is refused."""
    strict = make_settings(settings.var, evolution={"max_rounds": 1}, gate={"max_tokens_ratio_to_seed": 1.0})
    with open_services(strict) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-btok")
        orchestrator.close()
        budget = outcome.state["token_budget"]
        seed = services.registry.default_version()
        assert budget["seed_version"] == seed
        assert budget["value"] <= 80_000
        assert budget["value"] >= budget["seed_tokens_per_case"], "the budget never rounds below the seed's own cost"
        rejected = [v for v in services.registry.versions() if v.status == "rejected"]
        assert rejected, "the simulated verify patch costs more per case than the seed"
        checks = {c["name"]: c for c in rejected[0].gate["checks"]}
        assert not checks["tokens_within_budget"]["passed"]
        assert "x seed" in checks["tokens_within_budget"]["detail"]
        assert rejected[0].gate["stages"] == ["validation"], "dev is not spent once validation has failed"
        purposes = {r.purpose for r in services.traces.query(run_id="run-btok")}
        assert "evolve:candidate-dev" not in purposes
        assert any(e["stage"] == "token_budget" for e in services.registry.run_events("run-btok"))

        # A later run on the same parent starts with that loss already on the scheduler's record.
        signature = rejected[0].diagnosis["signature"]
        history = EvolutionOrchestrator(services)._bandit_history(seed)
        assert history[signature] == [0, len([v for v in rejected if v.diagnosis.get("signature") == signature])]
        later = EvolutionOrchestrator(services)
        second = later.start(run_id="run-btok-2")
        later.close()
        assert second.state["bandit"][signature][1] >= history[signature][1]


def test_a_passing_candidate_was_gated_on_validation_then_dev(settings):
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-two-stage")
        orchestrator.close()
        assert outcome.status == "awaiting_approval"
        view = services.registry.get_version(outcome.pending["version"])
        assert view.gate["stages"] == ["validation", "dev"]
        names = {c["name"] for c in view.gate["checks"]}
        assert {"dev_not_regressed", "changed_lines_executed_on_target"} <= names
        assert view.gate["candidate_dev"]["n_cases"] > 0
        assert "dev@simulated:sim-task" in view.scores
        assert not [r for r in services.traces.query() if r.split.startswith("test")], "test splits stay untouched"


# ---- diagnosis -------------------------------------------------------------------------


def _cluster(signature: str, n_cases: int, share: float, cluster_id: str = "C1") -> Cluster:
    return Cluster(
        cluster_id=cluster_id, signature=signature, reason="no_submission", stop_reason="model_stop", count=n_cases, share=share,
        example_case_ids=tuple(f"CASE-{i:04d}" for i in range(min(n_cases, 5))), mean_turns=5, hook_errors=0, n_cases=n_cases,
        label="harness_fault", suspect_module="verify",
    )  # fmt: skip


def test_only_recurring_clusters_get_a_patch():
    one_off, recurring = _cluster("sig-one", 1, 0.7), _cluster("sig-many", 3, 0.3, "C2")
    assert choose_cluster([one_off, recurring], {}, "largest", random.Random(0), min_cases=2).signature == "sig-many"
    assert choose_cluster([one_off], {}, "largest", random.Random(0), min_cases=2) is None
    assert choose_cluster([one_off], {}, "largest", random.Random(0), min_cases=1).signature == "sig-one"


def test_diagnoser_counts_cases_and_cases_solved_on_another_try():
    records = [
        rollout("A", seed=0, passed=False, stop_reason="model_stop"),
        rollout("A", seed=1, passed=True),
        rollout("B", seed=0, passed=False, stop_reason="model_stop"),
        rollout("B", seed=1, passed=False, stop_reason="model_stop"),
        rollout("C", seed=0, passed=False, stop_reason="model_stop"),
    ]
    clusters, _, _ = diagnose(
        records=records, history=[rollout("C", version="hold")], harness=None, max_clusters=5, mode="heuristic", handle=None
    )
    assert clusters[0].n_cases == 3
    assert clusters[0].member_case_ids == ("A", "B", "C")
    assert clusters[0].solved_elsewhere == 2, "A passes on another seed, C under an earlier version"


def _trajectory(case_id: str, passed: bool, *, seed: int = 0, version: str = "hcur", split: str = "dev") -> object:
    events = [
        {"type": "model", "turn": 0, "text": "I will page through the ledger first.", "tool_calls": [{"name": "list_ledger_entries", "args": {}}]},
        {"type": "tool", "turn": 0, "name": "list_ledger_entries", "args": {}, "status": "success", "raw_chars": 9000,
         "content": "LED-0001 capture 1250 " * 200, "modules": []},
        {"type": "stop", "turn": 1, "reason": "harness_stop:turn_limit"},
    ]  # fmt: skip
    return rollout(case_id, seed=seed, passed=passed, version=version, split=split, events=events,
                   **({} if passed else {"stop_reason": "harness_stop:turn_limit"}))  # fmt: skip


def test_trace_explorer_reads_and_searches_full_trajectories_within_its_records():
    explorer = TraceExplorer([_trajectory("A", False), _trajectory("A", True, version="hold"), _trajectory("B", False, seed=1)], "hcur")
    listed = json.loads(explorer.list_runs(passed=False))
    assert listed["total"] == 2
    assert listed["runs"][0]["signature"] == "no_submission:harness_stop:turn_limit"
    run = json.loads(explorer.read_run("A"))
    assert run["harness_version"] == "hcur"
    assert run["events"][0]["model_text"] == "I will page through the ledger first."
    assert "LED-0001" in run["events"][1]["result"], "tool results are readable, not just their size"
    assert json.loads(explorer.read_run("A", harness_version="hold"))["passed"] is True
    assert "available_version_seed_pairs" in json.loads(explorer.read_run("Z"))
    hits = json.loads(explorer.search_runs("page through"))
    assert hits["total_matches"] == 3
    assert len(explorer.search_runs("capture", limit=60)) <= MAX_RESPONSE_CHARS
    assert {t.name for t in explorer.tools()} == {"list_runs", "read_run", "search_runs", "harness_history"}


def test_optimizer_trace_tools_hold_dev_rollouts_only(settings):
    """The explorer the orchestrator builds has no validation or test rollouts in it."""
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        orchestrator.start(run_id="run-scope")
        explorer = orchestrator._explorer(services.registry.default_version())
        orchestrator.close()
        assert explorer.size > 0
        assert {r.split for r in explorer._records} == {"dev"}


def test_llm_diagnoser_and_proposer_can_search_trajectories(seed_harness, pack):
    records = [_trajectory(f"CASE-000{i}", False) for i in range(3)]
    explorer = TraceExplorer(records, "hcur")
    labels = {"labels": [{"cluster_id": "C1", "label": "harness_fault", "suspect_module": "control", "rationale": "stops while paging"}]}
    model = ScriptedModel(
        script=[call("search_runs", {"text": "page through"}), call("record_diagnosis", labels, "t2"), AIMessage(content="ok")]
    )
    clusters, _, _ = diagnose(
        records=records,
        history=[],
        harness=seed_harness,
        max_clusters=5,
        mode="llm",
        handle=ModelHandle(model, "scripted"),
        explorer=explorer,
    )
    assert clusters[0].labelled_by == "optimizer-model"
    assert any("total_matches" in str(m.content) for m in model.seen[-1]), "the search result reached the diagnoser"

    proposer_model = ScriptedModel(script=[call("read_run", {"case_id": "CASE-0001"}), AIMessage(content="no edit")])
    propose(
        harness=seed_harness, cluster=clusters[0], evidence=[], budget=60, blocked_literals=frozenset(), blocked_patterns=(),
        submit_tool_name=pack.submit_tool_name, handle=ModelHandle(proposer_model, "scripted"), max_attempts=1, max_model_calls=5,
        explorer=explorer, lineage=[{"version": "hprev", "module": "context", "diff": "+x"}],
    )  # fmt: skip
    brief = proposer_model.seen[0][-1].content
    assert "Accepted patches so far" in brief
    assert "3 cases" in brief
    assert any("I will page through" in str(m.content) for m in proposer_model.seen[-1])


# ---- ungated rewrite baseline ----------------------------------------------------------


def test_rewrite_baseline_changes_several_modules_in_one_session(seed_harness, pack):
    workspace = RewriteWorkspace(seed_harness, pack.submit_tool_name)
    assert "only these files" in workspace.write("harness.json", "{}")
    handle = ModelFactory(make_settings(seed_harness.path), pack).get("optimizer")
    cluster = _cluster("no_submission:model_stop", 3, 1.0)
    rewrite = rewrite_harness(
        harness=seed_harness, clusters=[cluster], evidence={}, submit_tool_name=pack.submit_tool_name, handle=handle, max_model_calls=10
    )
    assert rewrite.ok, rewrite.report.issues
    changed = {name for name, text in rewrite.sources.items() if text != seed_harness.sources[name]}
    assert changed == {"control.py", "verify.py"}
    assert "TURN_LIMIT = 24" in rewrite.sources["control.py"]


# ---- process flags and split roles ------------------------------------------------------


def test_recon_reports_unverified_submissions_as_a_process_flag():
    case = Case(case_id="CASE-0001", split="dev", payload={})
    resolution = {"categories": ["fee_netting"]}
    calculated = [{"type": "tool", "name": "calculate", "status": "success"}]
    failed_calc = [{"type": "tool", "name": "calculate", "status": "error"}]
    flags = ReconTaskPack.process_flags
    assert flags(case, resolution, [])["unverified_submission"] is True
    assert flags(case, resolution, failed_calc)["unverified_submission"] is True
    assert flags(case, resolution, calculated)["unverified_submission"] is False
    assert flags(case, {"categories": ["unexplained_variance"]}, [])["unverified_submission"] is False, "escalations carry no amount"
    assert flags(case, None, [])["unverified_submission"] is False
    stats = compute_stats([rollout(flags={"unverified_submission": True}), rollout("B", flags={"unverified_submission": False})])
    assert stats.flag_rates == {"unverified_submission": 0.5}


def test_runner_records_process_flags_on_every_rollout(settings):
    from evolve.runner import RolloutRequest

    with open_services(settings) as services:
        batch = services.runner.run(
            RolloutRequest(run_id="r", purpose="test", harness_version=services.registry.default_version(), split="dev", seeds=(0,))
        )
        assert all("unverified_submission" in r.flags for r in batch.records)
        assert "unverified_submission" in compute_stats(batch.records).flag_rates


def test_split_roles_are_checked_against_the_pack(pack, monkeypatch: pytest.MonkeyPatch):
    assert split_roles(pack) == SplitRoles()
    assert SplitRoles().check(["dev", "validation", "test_id", "test_ood"]) == []
    problems = SplitRoles(dev="train", primary_test="holdout").check(["dev", "validation", "test_id", "test_ood"])
    assert "split 'train' does not exist" in problems
    assert any("primary_test" in p for p in problems)
    assert SplitRoles(validation="dev").check(["dev", "test_id", "test_ood"])[-1].startswith("dev, validation and test")
    check_taskpack(pack)
    monkeypatch.setattr(type(pack), "split_roles", SplitRoles(dev="train"))
    with pytest.raises(ConfigError, match="misconfigured"):
        check_taskpack(pack)


def test_new_settings_have_paper_faithful_defaults():
    defaults = Settings(_env_file=None, models={"task": "t", "transfer": "t", "optimizer": "o"})
    assert defaults.gate.max_tokens_ratio_to_seed == 1.0
    assert defaults.gate.check_dev is True
    assert defaults.evolution.min_cluster_cases == 2
