"""Hash chains, trace store, registry, metrics and the promotion gate."""

import sqlite3
from pathlib import Path

import pytest

from controlplane.chain import ChainBroken, ChainedTable
from controlplane.gate import GatePolicy, changed_executable_lines, count_changed_lines, evaluate_gate, executable_lines
from controlplane.metrics import SplitStats, compute_stats
from controlplane.registry import Registry, RegistryError
from controlplane.traces import RolloutRecord, TraceStore


def rollout(case_id="CASE-0001", seed=0, passed=True, version="hseed", tokens=1000, **extra) -> RolloutRecord:
    base = {
        "run_id": "r1", "purpose": "test", "harness_version": version, "case_id": case_id, "split": "validation",
        "seed": seed, "model": "sim", "dataset_hash": "d", "stop_reason": "submitted", "turns": 5,
        "input_tokens": tokens, "output_tokens": 0, "latency_s": 1.0, "passed": passed,
        "reason": "ok" if passed else "no_submission",
    }  # fmt: skip
    return RolloutRecord(**{**base, **extra})


def test_chain_is_append_only_and_detects_tampering(tmp_path: Path):
    table = ChainedTable(tmp_path / "t.sqlite", "events", ("kind",))
    for index in range(5):
        table.append({"kind": "a" if index % 2 else "b"}, {"n": index})
    assert [row.payload["n"] for row in table.query({"kind": "a"})] == [1, 3]
    assert table.query(newest_first=True, limit=1)[0].seq == 5
    report = table.verify()
    assert report.ok
    assert report.rows == 5
    assert report.head == table.head()
    connection = sqlite3.connect(tmp_path / "t.sqlite")
    for statement in ("UPDATE events SET payload = '{}' WHERE seq = 2", "DELETE FROM events WHERE seq = 2"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(statement)
    # An attacker who removes the triggers still cannot hide an edit from the chain.
    connection.executescript("DROP TRIGGER events_no_update; UPDATE events SET payload = '{\"n\":99}' WHERE seq = 3;")
    connection.commit()
    broken = table.verify()
    assert not broken.ok
    assert broken.first_bad_seq == 3
    with pytest.raises(ChainBroken):
        table.require_intact()
    with pytest.raises(ValueError, match="unknown columns"):
        table.append({"nope": 1}, {})
    with pytest.raises(ValueError, match="identifiers"):
        ChainedTable(tmp_path / "x.sqlite", "bad name; drop", ())


def test_chain_detects_deleted_rows(tmp_path: Path):
    table = ChainedTable(tmp_path / "t.sqlite", "events", ())
    for index in range(4):
        table.append({}, {"n": index})
    connection = sqlite3.connect(tmp_path / "t.sqlite")
    connection.executescript("DROP TRIGGER events_no_delete; DELETE FROM events WHERE seq = 2;")
    connection.commit()
    assert table.verify().first_bad_seq == 3


def test_trace_store_round_trip_cache_and_parquet(tmp_path: Path):
    store = TraceStore(tmp_path / "traces.sqlite")
    first = store.record(rollout(events=[{"type": "model", "turn": 0}], executed_lines={"control.py": [1, 3]}))
    store.record(rollout(case_id="CASE-0002", passed=False))
    assert first.seq == 1
    assert store.get(1).events == [{"type": "model", "turn": 0}]
    assert store.get(99) is None
    assert [r.case_id for r in store.query(passed=0)] == ["CASE-0002"]
    assert store.cached(first.cache_key).seq == 1
    assert store.cached("missing") is None
    newer = store.record(rollout())
    assert store.cached(first.cache_key).seq == newer.seq, "the cache returns the latest rollout"
    assert store.verify().ok
    assert store.export_parquet(tmp_path / "out" / "rollouts.parquet") == 3
    import pyarrow.parquet as pq

    table = pq.read_table(tmp_path / "out" / "rollouts.parquet")
    assert table.num_rows == 3
    assert {"case_id", "passed", "events", "hash"} <= set(table.column_names)


def test_metrics_are_means_over_seeds_with_spread():
    records = [
        *[rollout(f"C{i}", seed=0, passed=i < 8) for i in range(10)],
        *[rollout(f"C{i}", seed=1, passed=i < 6, force_match=i == 9, tokens=2000) for i in range(10)],
    ]
    stats = compute_stats(records)
    assert stats.n_cases == 10
    assert stats.n_seeds == 2
    assert stats.pass_rate == pytest.approx(0.7)
    assert stats.pass_rate_spread == pytest.approx(0.1414, abs=1e-3)
    assert stats.pass_rate_by_seed == {"0": 0.8, "1": 0.6}
    assert stats.force_match_rate == pytest.approx(0.05)
    assert stats.tokens_per_case == pytest.approx(1500)
    assert stats.tokens_per_solved == pytest.approx(30000 / 14)
    assert stats.reasons == {"no_submission": 6, "ok": 14}
    assert compute_stats([]) == SplitStats.empty()
    assert compute_stats([rollout(passed=False)]).tokens_per_solved is None


OLD = "LIMIT = 12\n\n\ndef pre_turn(state):\n    if state['turn'] >= LIMIT:\n        return {'stop': 'limit'}\n    return None\n"


def test_changed_line_analysis():
    assert executable_lines(OLD) == {1, 4, 5, 6, 7}
    added_function = OLD + "\n\ndef _unused(x):\n    return x + 1\n"
    assert changed_executable_lines(OLD, added_function) == {11}, "a def header is not evidence the new code ran"
    new = OLD.replace("LIMIT = 12", "LIMIT = 24")
    assert changed_executable_lines(OLD, new) == {1}
    assert count_changed_lines(OLD, new) == 2
    comment_only = OLD.replace("LIMIT = 12", "LIMIT = 12  # twelve")
    assert changed_executable_lines(OLD, comment_only) == {1}
    docstring = '"""doc"""\n' + OLD
    assert changed_executable_lines(OLD, docstring) <= {1}
    deletion = OLD.replace("        return {'stop': 'limit'}\n", "        pass\n")
    assert changed_executable_lines(OLD, deletion) == {6}
    pure_delete = OLD.replace("    return None\n", "")
    assert changed_executable_lines(OLD, pure_delete) == {6}, "a deletion is anchored to the nearest surviving line"


def _stats(pass_rate=0.5, force=0.0, tokens=1000.0, hook_errors=0, n_cases=40, n_seeds=3) -> SplitStats:
    return SplitStats.empty().model_copy(
        update={
            "pass_rate": pass_rate,
            "force_match_rate": force,
            "tokens_per_case": tokens,
            "hook_errors": hook_errors,
            "n_cases": n_cases,
            "n_seeds": n_seeds,
        }
    )


POLICY = GatePolicy(max_mean_tokens_per_case=5000)


@pytest.mark.parametrize(
    ("candidate", "changed", "executed", "failed"),
    [
        (_stats(0.6), {3}, {1, 3}, ()),
        (_stats(0.5), {3}, {3}, ()),
        (_stats(0.6), {3}, {1, 2}, ("changed_lines_executed",)),
        (_stats(0.6), set(), {1}, ("changed_lines_executed",)),
        (_stats(0.475), {3}, {3}, ("validation_not_regressed",)),
        (_stats(0.6, force=0.025), {3}, {3}, ("force_match_not_increased",)),
        (_stats(0.6, tokens=5001), {3}, {3}, ("tokens_within_budget",)),
        (_stats(0.6, hook_errors=1), {3}, {3}, ("hook_errors_not_increased",)),
        (_stats(0.6, n_seeds=1), {3}, {3}, ("same_evaluation_size",)),
    ],
)
def test_gate_checks(candidate, changed, executed, failed):
    decision = evaluate_gate(candidate=candidate, parent=_stats(0.5), changed_lines=changed, executed_lines=executed, policy=POLICY)
    assert decision.failed == failed
    assert decision.passed == (not failed)


def test_gate_minimum_improvement_margin():
    policy = GatePolicy(max_mean_tokens_per_case=5000, min_improvement=0.05)
    assert not evaluate_gate(candidate=_stats(0.52), parent=_stats(0.5), changed_lines={1}, executed_lines={1}, policy=policy).passed
    assert evaluate_gate(candidate=_stats(0.55), parent=_stats(0.5), changed_lines={1}, executed_lines={1}, policy=policy).passed


def _registry(tmp_path: Path) -> Registry:
    registry = Registry(tmp_path / "registry.sqlite")
    registry.register_version("hseed", parent_id=None, module=None, diff="", diagnosis=None, actor="bootstrap")
    registry.promote("hseed", "bootstrap", {"note": "seed"})
    return registry


def test_registry_lifecycle_lineage_and_audit(tmp_path: Path):
    registry = _registry(tmp_path)
    assert registry.default_version() == "hseed"
    registry.register_version(
        "hc1", parent_id="hseed", module="control", diff="-12\n+24", diagnosis={"signature": "x"}, actor="proposer", run_id="r1"
    )
    assert registry.register_version("hc1", parent_id="hseed", module="control", diff="", diagnosis=None, actor="x").diff == "-12\n+24"
    registry.record_scores("hc1", "validation", "sim", {"pass_rate": 0.7}, "orchestrator", "r1")
    registry.record_gate("hc1", {"passed": True, "checks": []}, "gate", "r1")
    registry.request_approval("r1", "hc1", {"gate": True}, "orchestrator")
    registry.request_approval("r1", "hc1", {"gate": True}, "orchestrator")
    assert [a.version_id for a in registry.pending_approvals()] == ["hc1"]
    decided = registry.decide_approval("r1", "hc1", "approve", "test-approver", "fine")
    assert decided.approver == "test-approver"
    assert registry.pending_approvals() == []
    with pytest.raises(RegistryError, match="already decided"):
        registry.decide_approval("r1", "hc1", "reject", "someone-else")
    registry.promote("hc1", "test-approver", {"run": "r1"}, "r1")
    view = registry.get_version("hc1")
    assert view.status == "promoted"
    assert view.is_default
    assert view.approver == "test-approver"
    assert view.scores == {"validation@sim": {"pass_rate": 0.7}}
    assert view.gate["passed"]
    assert [v.version_id for v in registry.lineage("hc1")] == ["hseed", "hc1"]

    registry.register_version("hc2", parent_id="hc1", module="verify", diff="d", diagnosis=None, actor="proposer")
    registry.reject("hc2", "gate", "failed the gate", {"failed_checks": ["x"]})
    assert registry.get_version("hc2").status == "rejected"
    for bad in (lambda: registry.promote("hc2", "a", {}), lambda: registry.reject("hc2", "a", "again"), lambda: registry.rollback("hc2", "a", "r"),
                lambda: registry.rollback("hc1", "a", "already default"), lambda: registry.register_version("hx", parent_id="nope", module=None, diff="", diagnosis=None, actor="a"),
                lambda: registry.promote("unknown", "a", {}), lambda: registry.reject("hc1", "", "no actor"), lambda: registry.decide_approval("r9", "hc1", "approve", "a")):  # fmt: skip
        with pytest.raises(RegistryError):
            bad()

    registry.rollback("hseed", "test-operator", "regression in production")
    assert registry.default_version() == "hseed"
    assert registry.get_version("hc1").status == "rolled_back"
    assert registry.get_version("hseed").status == "promoted"
    registry.rollback("hc1", "test-operator", "false alarm")
    assert registry.default_version() == "hc1"
    assert registry.get_version("hseed").status == "rolled_back"

    registry.log_run_event("r1", "diagnosed", {"round": 0, "clusters": []})
    assert registry.run_ids() == ["r1"]
    assert registry.run_events("r1")[0]["stage"] == "diagnosed"
    export = registry.export()
    assert export["chain"]["ok"]
    assert export["default_version"] == "hc1"
    kinds = [event["kind"] for event in export["audit_log"]]
    assert kinds.count("rolled_back") == 2
    assert "run_event" not in kinds
    assert all(event["actor"] and event["ts"] and event["hash"] for event in export["audit_log"])
    promoted = next(e for e in export["audit_log"] if e["kind"] == "promoted" and e["version_id"] == "hc1")
    assert promoted["actor"] == "test-approver"
    assert promoted["payload"]["evidence"] == {"run": "r1"}
