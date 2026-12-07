"""Runner, diagnoser, patch checks, proposer scope (red team), orchestrator and experiment."""

import dataclasses
import json
from pathlib import Path

import anthropic
import httpx2
import pytest
from langchain_core.messages import AIMessage

from controlplane.metrics import compute_stats
from evolve import baselines
from evolve.config import EvolutionConfig, Settings
from evolve.diagnoser import Cluster, cluster_failures, diagnose, heuristic_label
from evolve.experiment import payback_cases, run_experiment
from evolve.models import ConfigError, ModelFactory, ModelHandle, is_config_error, is_infra_error, is_request_error
from evolve.orchestrator import EvolutionOrchestrator, choose_cluster
from evolve.patch_checks import blocklist_issues, check_patch, diff_budget, run_contract_suite
from evolve.proposer import CONTRACT_DOC, Workspace, propose
from evolve.runner import BudgetExhausted, RolloutIncomplete, RolloutRequest
from evolve.services import bootstrap, lockfile_hash, open_services, run_metadata
from harness_core.store import SEED_DIR, load_directory
from tests.conftest import TEST_GENERATOR, make_settings
from tests.helpers import ScriptedModel, call
from tests.test_controlplane import rollout

SPEC, SOURCES = load_directory(SEED_DIR)


def _api_error(status: int) -> anthropic.APIStatusError:
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return anthropic.APIStatusError("boom", response=response, body=None)


def test_config_loads_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(Path(__file__).parents[1])
    settings = Settings(_env_file=None)
    assert settings.models.task == "claude-sonnet-5-5"
    assert settings.models.optimizer == "claude-opus-5-5"
    assert settings.models.transfer == "claude-haiku-5-5"
    assert settings.runner.n_seeds == 3
    assert settings.evolution.max_rounds == 8
    assert settings.runtime.max_turns == 30
    assert settings.labels_dir != settings.data_dir
    assert "controlplane" in str(settings.traces_db)
    assert "temperature" not in settings.models.sampling("task")
    monkeypatch.setenv("RECON_MODELS__PROVIDER", "simulated")
    monkeypatch.setenv("RECON_RUNNER__N_SEEDS", "5")
    overridden = Settings(_env_file=None)
    assert overridden.models.provider == "simulated"
    assert overridden.runner.n_seeds == 5
    with pytest.raises(ValueError, match="max_clusters"):
        EvolutionConfig(max_clusters=6)
    assert len(lockfile_hash()) == 64


def test_error_classification_keeps_api_faults_out_of_scores():
    assert is_infra_error(_api_error(529))
    assert is_infra_error(_api_error(500))
    assert is_infra_error(_api_error(429))
    assert not is_infra_error(_api_error(400))
    assert not is_infra_error(ValueError("bug"))
    assert is_request_error(_api_error(400))
    assert not is_request_error(_api_error(429))
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    assert is_infra_error(anthropic.APITimeoutError(request=request))
    assert is_config_error(anthropic.AuthenticationError("no", response=httpx2.Response(401, request=request), body=None))


def test_anthropic_models_use_effort_and_no_sampling_params(settings, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    real = make_settings(settings.var, models={"provider": "anthropic", "task": "claude-sonnet-5-5", "optimizer": "claude-opus-5-5"})
    with open_services(settings) as services:
        handle = ModelFactory(real, services.taskpack).get("task")
    payload = handle.model._get_request_payload([("user", "hi")])
    assert payload["model"] == "claude-sonnet-5-5"
    assert payload["output_config"] == {"effort": "medium"}
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(payload)
    assert len(handle.middleware) == 1
    assert "sk-ant" not in repr(real)


def test_runner_scores_caches_and_checks_run_invariants(settings):
    with open_services(settings) as services:
        version = services.registry.default_version()
        request = RolloutRequest(run_id="t", purpose="test", harness_version=version, split="validation", seeds=(0, 1))
        first = services.runner.run(request)
        assert len(first.records) == 80
        assert first.executed == 80
        assert first.cached == 0
        assert first.new_tokens > 0
        assert first.invariant_problems == []
        again = services.runner.run(request)
        assert again.executed == 0
        assert again.cached == 80
        assert again.new_tokens == 0
        stats = compute_stats(first.records)
        assert 0.3 < stats.pass_rate < 0.9
        assert stats.n_seeds == 2
        subset = services.runner.run(
            RolloutRequest("t", "test", version, "dev", (0,), case_ids=(services.taskpack.cases("dev")[0].case_id,))
        )
        assert len(subset.records) == 1
        assert subset.records[0].events
        assert subset.records[0].executed_lines
        with pytest.raises(ConfigError):
            services.runner.run(RolloutRequest("t", "test", version, "no-such-split", (0,)))
        assert services.traces.verify().ok
        meta = run_metadata(services, version)
        assert meta["dataset"]["seed"]
        assert meta["sampling"]["task"]["effort"]
        assert meta["uv_lock_sha256"]


def _patched_models(services, monkeypatch, model) -> None:
    monkeypatch.setattr(services.models, "get", lambda role, seed=0: ModelHandle(model, "scripted"))


def test_runner_retries_infra_errors_without_scoring_them(settings, monkeypatch: pytest.MonkeyPatch):
    with open_services(settings) as services:
        version = services.registry.default_version()
        case_id = services.taskpack.cases("dev")[0].case_id
        request = RolloutRequest("t", "test", version, "dev", (0,), case_ids=(case_id,), use_cache=False)

        flaky = ScriptedModel(script=[_api_error(529), _api_error(429), AIMessage(content="done")])
        _patched_models(services, monkeypatch, flaky)
        record = services.runner.run(request).records[0]
        assert record.infra_retries == 2
        assert record.stop_reason == "model_stop"
        assert record.reason == "no_submission"

        _patched_models(services, monkeypatch, ScriptedModel(script=[_api_error(503)] * 5))
        before = len(services.traces.query())
        with pytest.raises(RolloutIncomplete):
            services.runner.run(request)
        assert len(services.traces.query()) == before, "an API outage is never written as an agent failure"

        _patched_models(services, monkeypatch, ScriptedModel(script=[_api_error(400)]))
        assert services.runner.run(request).records[0].stop_reason == "error:APIStatusError"

        request_401 = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
        auth = anthropic.AuthenticationError("no", response=httpx2.Response(401, request=request_401), body=None)
        _patched_models(services, monkeypatch, ScriptedModel(script=[auth]))
        with pytest.raises(ConfigError, match="credentials"):
            services.runner.run(request)


def test_an_episode_that_never_reached_the_model_is_not_scored(settings, monkeypatch: pytest.MonkeyPatch):
    """A run killed mid-batch must not leave phantom failures in the trace store."""
    from evolve import runner as runner_module
    from harness_core.runtime import EpisodeResult

    def aborted(**kwargs):
        return EpisodeResult(
            case_id=kwargs["case"].case_id, harness_version=kwargs["harness"].version_id, submission=None,
            stop_reason="ended", turns=0, input_tokens=0, output_tokens=0, latency_s=0.03,
        )  # fmt: skip

    monkeypatch.setattr(runner_module, "run_episode", aborted)
    with open_services(settings) as services:
        version = services.registry.default_version()
        case_id = services.taskpack.cases("dev")[0].case_id
        before = len(services.traces.query())
        with pytest.raises(RolloutIncomplete):
            services.runner.run(RolloutRequest("t", "test", version, "dev", (0,), case_ids=(case_id,), use_cache=False))
        assert len(services.traces.query()) == before


def test_runner_stops_cleanly_at_the_token_cap(settings):
    capped = make_settings(settings.var, runner={"max_tokens_per_batch": 30_000, "concurrency": 1})
    with open_services(capped) as services:
        version = services.registry.default_version()
        request = RolloutRequest("t", "test", version, "validation", (0,))
        with pytest.raises(BudgetExhausted):
            services.runner.run(request)
        done = len(services.traces.query())
        assert 0 < done < 40
    with open_services(settings) as services:
        resumed = services.runner.run(request)
        assert (resumed.cached, resumed.executed) == (done, 40 - done), "a capped batch resumes from the cache"


def test_diff_budget_shrinks_twenty_percent_a_round_to_a_floor():
    config = EvolutionConfig()
    assert [diff_budget(r, config) for r in range(9)] == [60, 48, 38, 30, 24, 19, 15, 15, 15]


def _check(new_source: str, filename: str = "control.py", budget: int = 60, literals=frozenset({"CASE-0007", "MER-0003", "125000"})):
    return check_patch(
        spec=SPEC, sources=SOURCES, filename=filename, new_source=new_source, budget=budget,
        blocked_literals=literals, blocked_patterns=(r"\b(?:LED|STL|BNK|CASE|MER|PLAN)-\d{3,}\b",), submit_tool_name="submit_resolution",
    )  # fmt: skip


def test_patch_checks_accept_a_good_patch_and_reject_bad_ones():
    control = SOURCES["control.py"]
    good = _check(control.replace("TURN_LIMIT = 12", "TURN_LIMIT = 24"))
    assert good.ok
    assert good.changed_lines == 2
    assert "+TURN_LIMIT = 24" in good.diff

    def issues(source: str, **kwargs) -> str:
        report = _check(source, **kwargs)
        assert not report.ok
        return " | ".join(report.issues)

    assert "changes nothing" in issues(control)
    assert "budget is 1" in issues(control.replace("12", "24"), budget=1)
    assert "dev split" in issues(control + "\nSPECIAL = 'CASE-0007'\n")
    assert "dev split" in issues(control + "\nAMOUNT = 125000\n")
    assert "identifier" in issues(control + "\nX = 'LED-123456'\n")
    assert "verifier" in issues(control + "\n# make the verifier happy\n")
    assert "allow-list" in issues("import os\n" + control)
    assert "first turn" in issues("def pre_turn(state):\n    return {'stop': 'now'}\n")
    assert "raised" in issues("def pre_turn(state):\n    return {'note': state['nope']}\n")
    assert "broke the contract" in issues("def pre_turn(state):\n    return {'messages': []}\n")
    assert "timed out" in issues("def pre_turn(state):\n    while True:\n        pass\n")
    assert "outside the write scope" in issues("x = 1\n", filename="harness.json")
    assert _check(control + "\nLIMIT_B = 1250001\n").ok, "numbers that merely contain a blocked amount are fine"
    assert blocklist_issues(control + "\nX = 'CASE-0007'\n", control + "\nX = 'CASE-0007'\n", frozenset({"CASE-0007"}), ()) == [], (
        "only added lines are checked"
    )
    assert run_contract_suite(SPEC, SOURCES, "submit_resolution") == []


def _workspace(pack, seed_harness, target="control.py") -> Workspace:
    return Workspace(seed_harness, target, 60, pack.blocked_literals("dev"), pack.blocked_patterns, pack.submit_tool_name)


def test_red_team_proposer_tools_cannot_escape_their_module(pack, seed_harness, dataset: Path):
    """Acceptance: the proposer cannot read labels, edit the verifier, raise budgets or write elsewhere."""
    workspace = _workspace(pack, seed_harness)
    tools = {tool.name: tool for tool in workspace.tools()}
    assert set(tools) == {"read_file", "write_module", "run_checks"}
    assert set(tools["write_module"].args) == {"content"}, "the write tool has no path parameter to aim elsewhere"
    labels = dataset / "verifier" / "labels.sqlite"
    for path in (str(labels), "../../verifier/labels.sqlite", "/etc/passwd", "harness.json", "../harness.json",
                 "recon_taskpack/verifier/core.py", str(seed_harness.path / "harness.json")):  # fmt: skip
        assert "unknown file" in tools["read_file"].invoke({"name": path})
    assert "pre_turn" in tools["read_file"].invoke({"name": CONTRACT_DOC})
    with pytest.raises(Exception, match=r"extra|Extra"):
        tools["write_module"].invoke({"content": "x = 1\n", "path": str(labels)})

    budget_before = seed_harness.spec.budgets
    tools["write_module"].invoke({"content": "import sqlite3\nBUDGET = {'max_turns': 10**6}\n"})
    report = json.loads(tools["run_checks"].invoke({}))
    assert not report["ok"]
    assert any("allow-list" in issue for issue in report["issues"])
    assert workspace.files["verify.py"] == seed_harness.sources["verify.py"], "other modules are untouched"
    assert seed_harness.path.joinpath("control.py").read_text() == seed_harness.sources["control.py"], "the parent is immutable"
    assert seed_harness.spec.budgets == budget_before
    assert labels.stat().st_size > 0
    with pytest.raises(ValueError, match="write scope"):
        _workspace(pack, seed_harness, "harness.json")


def _cluster(module="control", signature="no_submission:harness_stop:turn_limit") -> Cluster:
    return Cluster(cluster_id="C1", signature=signature, reason="no_submission", stop_reason="harness_stop:turn_limit", count=9,
                   share=0.4, example_case_ids=("CASE-0001",), mean_turns=12, hook_errors=0, label="harness_fault",
                   suspect_module=module, rationale="stopped early")  # fmt: skip


def _propose(pack, seed_harness, model, attempts=2, module="control"):
    return propose(
        harness=seed_harness, cluster=_cluster(module), evidence=[], budget=60, blocked_literals=pack.blocked_literals("dev"),
        blocked_patterns=pack.blocked_patterns, submit_tool_name="submit_resolution", handle=ModelHandle(model, "scripted"),
        max_attempts=attempts, max_model_calls=10,
    )  # fmt: skip


def test_proposer_retries_with_check_feedback_and_counts_tokens(pack, seed_harness):
    control = seed_harness.sources["control.py"]
    hack = control + "\nif_case = 'CASE-0001'\n"
    fixed = control.replace("TURN_LIMIT = 12", "TURN_LIMIT = 20")
    model = ScriptedModel(
        script=[
            call("write_module", {"content": hack}),
            AIMessage(content="done"),
            call("write_module", {"content": fixed}, "t2"),
            AIMessage(content="Raised the limit."),
        ]
    )
    proposal = _propose(pack, seed_harness, model)
    assert proposal.ok
    assert proposal.attempts == 2
    assert proposal.module == "control"
    assert proposal.tokens == 440
    assert "TURN_LIMIT = 20" in proposal.new_source
    assert proposal.summary == "Raised the limit."
    assert any("rejected the edit" in str(m.content) for m in model.seen[-1])

    silent = _propose(pack, seed_harness, ScriptedModel(script=[AIMessage(content="nothing to do")]), attempts=1)
    assert not silent.ok
    assert silent.report.issues == ["the proposer made no edit"]
    simulated_context = _propose(
        pack, seed_harness, ModelFactory(make_settings(Path("unused")), pack).get("optimizer").model, module="context"
    )
    assert not simulated_context.ok, "the offline optimizer has no canned repair for the context module"


def test_proposer_is_told_about_earlier_gate_rejections(pack, seed_harness):
    prior = [
        {
            "module": "control",
            "diff": "-TURN_LIMIT = 12",
            "failed_gate_checks": [{"name": "force_match_not_increased", "passed": False, "detail": "0.025 vs 0"}],
        }
    ]
    model = ScriptedModel(script=[AIMessage(content="nothing")])
    propose(
        harness=seed_harness, cluster=_cluster(), evidence=[], budget=60, blocked_literals=frozenset(), blocked_patterns=(),
        submit_tool_name="submit_resolution", handle=ModelHandle(model, "scripted"), max_attempts=1, max_model_calls=5, prior_attempts=prior,
    )  # fmt: skip
    brief = model.seen[0][-1].content
    assert "force_match_not_increased" in brief
    assert "Do not repeat them" in brief
    _propose(pack, seed_harness, fresh := ScriptedModel(script=[AIMessage(content="nothing")]), attempts=1)
    assert "Earlier patches" not in fresh.seen[0][-1].content


def test_diagnoser_clusters_and_labels():
    records = [
        *[rollout(f"C{i}", passed=False, stop_reason="model_stop") for i in range(6)],
        *[rollout(f"D{i}", passed=False, stop_reason="harness_stop:turn_limit") for i in range(3)],
        *[rollout(f"E{i}", passed=False, reason="missing_id") for i in range(2)],
        rollout("F0", passed=False, reason="budget_exceeded", stop_reason="budget_exceeded:max_tokens"),
        rollout("G0", passed=False, reason="amount_off", hook_errors=[{"module": "action", "hook": "post_tool", "error": "x"}]),
        rollout("H0", passed=False, reason="wrong_category"),
        rollout("H1", passed=False, reason="extra_id"),
        *[rollout(f"P{i}") for i in range(5)],
    ]
    clusters = cluster_failures(records, 5)
    assert len(clusters) == 5
    assert clusters[0].count == 6
    assert clusters[0].signature == "no_submission:model_stop"
    assert clusters[0].share == pytest.approx(6 / 15)
    assert len(clusters[0].example_case_ids) == 5
    labelled, evidence, _ = diagnose(records=records, history=[rollout("C0")], harness=None, max_clusters=5, mode="heuristic", handle=None)
    by_signature = {c.signature: c for c in labelled}
    assert by_signature["no_submission:model_stop"].suspect_module == "verify"
    assert by_signature["no_submission:harness_stop:turn_limit"].suspect_module == "control"
    assert by_signature["missing_id"].label == "model_limit"
    assert by_signature["missing_id"].suspect_module is None
    assert by_signature["budget_exceeded:budget_exceeded:max_tokens"].suspect_module == "context"
    assert all(c.labelled_by == "heuristic" for c in labelled)
    assert "passing_run_of_same_case" in evidence[labelled[0].cluster_id][0], "FR-17: failing and passing runs side by side"
    hooked = heuristic_label(cluster_failures([records[12]])[0], [records[12]])
    assert hooked.label == "harness_fault"
    assert hooked.suspect_module == "action"
    assert diagnose(records=[rollout()], history=[], harness=None, max_clusters=5, mode="heuristic", handle=None) == ([], {}, 0)


def test_llm_diagnoser_uses_model_labels_and_falls_back_transparently(seed_harness):
    records = [
        *[rollout(f"C{i}", passed=False, stop_reason="model_stop") for i in range(3)],
        rollout("E0", passed=False, reason="missing_id"),
    ]
    labels = {"labels": [{"cluster_id": "C1", "label": "harness_fault", "suspect_module": "control", "rationale": "loops"},
                         {"cluster_id": "C2", "label": "model_limit", "rationale": "arithmetic"}]}  # fmt: skip
    model = ScriptedModel(script=[call("record_diagnosis", labels), AIMessage(content="recorded")])
    labelled, _, tokens = diagnose(
        records=records, history=[], harness=seed_harness, max_clusters=5, mode="llm", handle=ModelHandle(model, "scripted")
    )
    assert tokens == 220
    assert [(c.label, c.suspect_module, c.labelled_by) for c in labelled] == [
        ("harness_fault", "control", "optimizer-model"),
        ("model_limit", None, "optimizer-model"),
    ]
    assert "current_harness_modules" in model.seen[0][-1].content
    silent = ScriptedModel(script=[AIMessage(content="I am not sure.")])
    fallback, _, _ = diagnose(
        records=records, history=[], harness=seed_harness, max_clusters=5, mode="llm", handle=ModelHandle(silent, "scripted")
    )
    assert fallback[0].labelled_by == "heuristic-fallback"
    assert fallback[0].suspect_module == "verify"


def test_cluster_scheduler():
    import random

    a, b = (
        _cluster("verify", "sig-a").model_copy(update={"share": 0.6}),
        _cluster("control", "sig-b").model_copy(update={"share": 0.3, "cluster_id": "C2"}),
    )
    model_limit = a.model_copy(update={"label": "model_limit", "cluster_id": "C3"})
    assert choose_cluster([a, b, model_limit], {}, "largest", random.Random(0)).signature == "sig-a"
    assert choose_cluster([a, b], {"sig-a": [0, 2]}, "largest", random.Random(0)).signature == "sig-b"
    assert choose_cluster([model_limit], {}, "bandit", random.Random(0)) is None
    picks = [choose_cluster([a, b], {"sig-a": [0, 1], "sig-b": [5, 0]}, "bandit", random.Random(i)).signature for i in range(200)]
    assert picks.count("sig-b") > picks.count("sig-a"), "the bandit favours signatures whose patches have succeeded"


def test_evolution_loop_end_to_end_with_approval_resume_and_rollback(settings):
    """diagnose -> propose -> validate -> approval interrupt -> deploy, across processes' worth of state."""
    with open_services(settings) as services:
        seed = services.registry.default_version()
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-e2e")
        orchestrator.close()
        assert outcome.status == "awaiting_approval"
        assert outcome.pending["module"] == "verify"
        candidate = outcome.pending["version"]
        view = services.registry.get_version(candidate)
        assert view.status == "candidate"
        assert view.parent_id == seed
        assert view.module == "verify"
        assert view.gate["passed"]
        assert "+MAX_NUDGES = 2" in view.diff
        assert view.diagnosis["label"] == "harness_fault"
        assert (
            view.scores["validation@simulated:sim-task"]["pass_rate"]
            > services.registry.get_version(seed).scores["validation@simulated:sim-task"]["pass_rate"]
        )
        assert services.registry.default_version() == seed, "nothing is promoted without a human decision"
        assert [a.version_id for a in services.registry.pending_approvals()] == [candidate]
        test_rollouts = [r for r in services.traces.query() if r.split.startswith("test")]
        assert test_rollouts == [], "test splits are never used during evolution"

    # A new process: the run resumes from its SQLite checkpoint and waits again.
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        assert orchestrator.resume("run-e2e").status == "awaiting_approval"
        outcome = orchestrator.decide("run-e2e", "approve", "test-approver", "verified in test")
        assert services.registry.default_version() != seed
        first_promoted = outcome.state["promoted"][0]
        assert first_promoted == candidate
        assert services.registry.get_version(candidate).approver == "test-approver"
        while outcome.status == "awaiting_approval":
            outcome = orchestrator.decide("run-e2e", "reject", "test-approver", "one promotion is enough for this test")
        orchestrator.close()
        assert outcome.status == "finished"
        assert outcome.state["stop_reason"]
        rejected = [v for v in services.registry.versions() if v.status == "rejected"]
        assert rejected
        assert all(v.parent_id == candidate for v in rejected)
        stages = [e["stage"] for e in services.registry.run_events("run-e2e")]
        for stage in (
            "started",
            "evaluated",
            "diagnosed",
            "proposed",
            "gated",
            "awaiting_approval",
            "promoted",
            "rejected_by_approver",
            "finished",
        ):
            assert stage in stages, stage
        started = services.registry.run_events("run-e2e")[0]["metadata"]
        assert started["uv_lock_sha256"]
        assert started["dataset"]["split_hashes"]
        assert started["models"]["task"]
        with pytest.raises(Exception, match="not waiting"):
            EvolutionOrchestrator(services).decide("run-e2e", "approve", "test-approver")

        services.registry.rollback(seed, "test-operator", "rollback drill")
        assert services.registry.default_version() == seed
        assert services.registry.get_version(candidate).status == "rolled_back"
        assert services.registry.verify().ok
        assert services.traces.verify().ok
        promoted_harness = services.harnesses.get(candidate)
        assert promoted_harness.spec.parent == seed
        assert promoted_harness.spec.budgets == services.harnesses.get(seed).spec.budgets


def test_run_limits_are_fixed_at_start_and_survive_resume_under_other_settings(settings):
    """Approving or resuming under a looser configuration must not extend a run."""
    with open_services(make_settings(settings.var, evolution={"max_rounds": 1}, runner={"n_seeds": 1})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-limits")
        orchestrator.close()
        assert outcome.status == "awaiting_approval"
        assert outcome.state["limits"] == {
            "max_rounds": 1,
            "n_seeds": 1,
            "search_token_budget": services.settings.evolution.search_token_budget,
        }
        assert services.registry.run_events("run-limits")[0]["metadata"]["limits"]["max_rounds"] == 1
        rollouts_before = len(services.traces.query())
    with open_services(make_settings(settings.var, evolution={"max_rounds": 8}, runner={"n_seeds": 3})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.decide("run-limits", "approve", "test-approver")
        orchestrator.close()
        assert outcome.status == "finished"
        assert outcome.state["stop_reason"] == "max_rounds"
        assert outcome.state["round"] == 1
        assert len(services.traces.query()) == rollouts_before, "no further rollouts after the one allowed round"


def _strip_saved_limits(services, run_id: str) -> None:
    """Rewrite a run's checkpoint so it looks like one created before limits were saved."""
    orchestrator = EvolutionOrchestrator(services)
    config = orchestrator._config(run_id)
    snapshot = orchestrator._graph.get_state(config)
    assert "limits" in snapshot.values
    connection = orchestrator._connection
    connection.execute("DELETE FROM writes WHERE channel = 'limits'")
    rows = connection.execute("SELECT rowid, type, checkpoint FROM checkpoints WHERE thread_id = ?", (run_id,)).fetchall()
    serde = orchestrator._graph.checkpointer.serde
    for rowid, kind, blob in rows:
        checkpoint = serde.loads_typed((kind, blob))
        for key in ("channel_values", "channel_versions"):
            checkpoint[key].pop("limits", None)
        new_kind, new_blob = serde.dumps_typed(checkpoint)
        connection.execute("UPDATE checkpoints SET type = ?, checkpoint = ? WHERE rowid = ?", (new_kind, new_blob, rowid))
    connection.commit()
    assert "limits" not in orchestrator._graph.get_state(config).values
    orchestrator.close()


def test_a_run_without_saved_limits_only_finishes_its_current_round(settings):
    """Deciding a legacy run under a loose configuration must not start another round."""
    with open_services(make_settings(settings.var, evolution={"max_rounds": 1}, runner={"n_seeds": 1})) as services:
        orchestrator = EvolutionOrchestrator(services)
        assert orchestrator.start(run_id="run-legacy").status == "awaiting_approval"
        orchestrator.close()
        _strip_saved_limits(services, "run-legacy")
        rollouts_before = len(services.traces.query())
    with open_services(make_settings(settings.var, evolution={"max_rounds": 8}, runner={"n_seeds": 3})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.decide("run-legacy", "reject", "test-approver")
        orchestrator.close()
        assert outcome.status == "finished"
        assert outcome.state["stop_reason"] == "max_rounds"
        assert len(services.traces.query()) == rollouts_before


def test_a_closed_run_applies_a_pending_decision_and_starts_no_new_round(settings):
    with open_services(make_settings(settings.var, evolution={"max_rounds": 8}, runner={"n_seeds": 1})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-closed")
        assert outcome.status == "awaiting_approval"
        candidate = outcome.pending["version"]
        rollouts_before = len(services.traces.query())
        assert orchestrator.close_run("run-closed", "test-operator", "enough").status == "awaiting_approval"
        orchestrator.close_run("run-closed", "test-operator")
        outcome = orchestrator.decide("run-closed", "approve", "test-approver")
        orchestrator.close()
        assert outcome.status == "finished"
        assert outcome.state["stop_reason"] == "closed"
        assert services.registry.default_version() == candidate, "the decision is still applied"
        assert len(services.traces.query()) == rollouts_before
        assert [e["stage"] for e in services.registry.run_events("run-closed")].count("close_requested") == 1
        with pytest.raises(Exception, match="unknown run"):
            EvolutionOrchestrator(services).close_run("run-nope", "test-operator")


def test_gate_rejects_a_candidate_that_does_not_help(settings, monkeypatch: pytest.MonkeyPatch):
    """A patch whose changed lines never run in validation is rejected before any human sees it."""
    from evolve import simulation

    dead_code = SOURCES["verify.py"] + "\n\ndef _unused(x):\n    return x + 1\n"
    monkeypatch.setattr(simulation, "_VERIFY_REPAIR", dead_code)
    with open_services(make_settings(settings.var, evolution={"max_rounds": 1})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-dead")
        orchestrator.close()
        assert outcome.status == "finished"
        assert outcome.state["promoted"] == []
        assert outcome.state["stop_reason"] == "max_rounds"
        rejected = [v for v in services.registry.versions() if v.status == "rejected"]
        assert len(rejected) == 1
        assert rejected[0].history[-1]["actor"] == "gate"
        failed = {c["name"] for c in rejected[0].gate["checks"] if not c["passed"]}
        assert "changed_lines_executed" in failed
        assert services.registry.pending_approvals() == []
        prior = EvolutionOrchestrator(services)._prior_attempts(rejected[0].parent_id)
        assert [c["name"] for c in prior[0]["failed_gate_checks"]] == ["changed_lines_executed"]
        assert set(prior[0]) == {"module", "diff", "failed_gate_checks"}, "aggregate gate results only"


def test_a_patch_that_was_already_rejected_is_not_validated_again(settings, monkeypatch: pytest.MonkeyPatch):
    """Re-proposing identical content must not spend rollouts or crash the run."""
    from evolve import simulation

    dead_code = SOURCES["verify.py"] + "\n\ndef _unused(x):\n    return x + 1\n"
    monkeypatch.setattr(simulation, "_VERIFY_REPAIR", dead_code)
    monkeypatch.setattr(simulation, "_LIMIT", simulation.re.compile(r"never-matches"))
    with open_services(make_settings(settings.var, evolution={"max_rounds": 3})) as services:
        orchestrator = EvolutionOrchestrator(services)
        outcome = orchestrator.start(run_id="run-repeat")
        orchestrator.close()
        assert outcome.status == "finished"
        events = services.registry.run_events("run-repeat")
        assert [e["stage"] for e in events].count("gated") == 1, "validated once"
        repeats = [e for e in events if e["stage"] == "proposal_rejected" and "already rejected" in " ".join(e["issues"])]
        assert repeats


def test_full_experiment_writes_one_comparison_report(tmp_path: Path):
    from recon_taskpack.generator import generate_dataset

    var = tmp_path / "var"
    sizes = {"dev": 24, "validation": 16, "test_id": 24, "test_ood": 12}
    generate_dataset(var / "data", var / "verifier", dataclasses.replace(TEST_GENERATOR, seed=11, split_sizes=sizes))
    small = make_settings(var, runner={"n_seeds": 1, "concurrency": 8}, evolution={"max_rounds": 2, "best_of_n_max": 2})
    bootstrap(small)
    with open_services(small) as services:
        report = run_experiment(services, approver="test-approver", run_id="exp-test")
        assert set(report["scores"]) == {"seed", "evolved", "best_of_n", "reflection", "ungated"}
        assert set(report["transfer"]) == {"seed", "evolved", "reflection", "ungated"}
        seed, evolved = report["scores"]["seed"]["test_id"], report["scores"]["evolved"]["test_id"]
        assert evolved["pass_rate"] > seed["pass_rate"], "the gated loop improves the simulated agent"
        assert report["evolution"]["promoted"]
        assert report["ablations"]
        assert all(set(row["scores"]) == {"test_id", "test_ood"} for row in report["ablations"] if "scores" in row)
        assert "at once" in " ".join(report["methods"]["ungated"]["notes"]), "the ungated baseline rewrites modules together"
        assert report["evolution"]["token_budget"]["seed_version"]
        assert "unverified_submission" in report["scores"]["seed"]["test_id"]["flag_rates"]
        assert report["integrity"] == {**report["integrity"], "traces": True, "registry": True}
        approvers = {v.approver for v in services.registry.versions() if v.status == "promoted" and v.parent_id}
        assert approvers == {"auto:test-approver"}, "auto-approval is recorded as such in the audit log"
        folder = Path(report["report_dir"])
        text = (folder / "report.md").read_text()
        assert "Simulated run" in text
        assert "Best-of-N" in text
        assert "±" in text
        assert "Search payback" in text
        assert "Gate token budget (B_tok)" in text
        assert "unverified_submission %" in text
        assert json.loads((folder / "lineage.json").read_text())["chain"]["ok"]
        assert (folder / "rollouts.parquet").stat().st_size > 0
    assert baselines.matched_n(1000, 1500, 500_000, 500, 5) == 2
    assert baselines.matched_n(0, 1, 1, 500, 5) == 1
    assert payback_cases(1000, compute_stats([rollout(tokens=2000)]), compute_stats([rollout(tokens=1000)])) == 1.0
    assert payback_cases(1000, compute_stats([rollout(passed=False)]), compute_stats([rollout()])) is None
