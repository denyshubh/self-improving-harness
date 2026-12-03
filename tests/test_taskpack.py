"""Generator, tools, calculator, verifier and the label boundary."""

import json
import re
import sqlite3
from pathlib import Path

import pytest

from harness_core.taskpack import SubmissionSink
from recon_taskpack.calculator import CalculationError, calculate
from recon_taskpack.generator import GeneratorConfig, build_world, generate_dataset, split_hash
from recon_taskpack.models import Resolution
from recon_taskpack.solver import solve
from recon_taskpack.store import ReadOnlyStore
from recon_taskpack.tools import build_tools
from recon_taskpack.verifier.core import LabelStore, run_invariants, verify_case
from recon_taskpack.verifier.service import handle
from tests.conftest import TEST_GENERATOR
from tests.helpers import VALID_SUBMISSION


@pytest.fixture(scope="module")
def store(dataset: Path) -> ReadOnlyStore:
    return ReadOnlyStore(dataset / "data" / "recon.sqlite")


@pytest.fixture(scope="module")
def labels(dataset: Path) -> LabelStore:
    return LabelStore(dataset / "verifier" / "labels.sqlite")


def _solved(store, case: dict) -> dict:
    s = solve(store, case)
    return {
        "categories": s.categories, "matched": {"ledger": s.ledger, "settlement": s.settlement, "bank": s.bank},
        "adjustment_minor": s.adjustment_minor, "currency": case["currency"],
        "evidence": [{"tool": "t", "reference": "r", "note": "n"}], "confidence": "high", "rationale": "r",
    }  # fmt: skip


def test_dataset_has_fixed_splits_and_is_reproducible(store, tmp_path):
    manifest = store.manifest()
    assert manifest["split_sizes"] == {"dev": 60, "validation": 40, "test_id": 100, "test_ood": 60}
    for split, digest in manifest["split_hashes"].items():
        assert split_hash([c["case_id"] for c in store.cases(split)]) == digest
    again = generate_dataset(tmp_path / "d", tmp_path / "l", TEST_GENERATOR)
    assert again["dataset_hash"] == manifest["dataset_hash"]
    other = build_world(GeneratorConfig(seed=7, split_sizes={"dev": 10}))
    assert len(other.rows["cases"]) == 10
    with pytest.raises(FileExistsError):
        generate_dataset(tmp_path / "d", tmp_path / "l", TEST_GENERATOR)


def test_splits_use_disjoint_merchants_and_about_ten_percent_escalate(store, labels):
    merchants = {split: {c["merchant_id"] for c in store.cases(split)} for split in store.splits()}
    names = sorted(merchants)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not merchants[a] & merchants[b]
    for split in names:
        cases = store.cases(split)
        escalate = sum(labels.get(c["case_id"]).escalate for c in cases)
        assert 0.08 <= escalate / len(cases) <= 0.12
    dev_categories = {cat for c in store.cases("dev") for cat in labels.get(c["case_id"]).categories}
    assert len(dev_categories) == 8, "dev covers all eight exception types"
    assert any(len(labels.get(c["case_id"]).categories) == 2 for c in store.cases("test_ood"))


def test_every_case_is_solvable_from_public_data_alone(store, labels):
    """The independent rule-based solver must reproduce every label, to the minor unit."""
    seen: set[str] = set()
    for split in store.splits():
        for case in store.cases(split):
            verdict = verify_case(store, labels, case["case_id"], _solved(store, case), "submitted")
            assert verdict.passed, (case["case_id"], verdict.reason, verdict.detail)
            truth = labels.get(case["case_id"])
            ids = {*truth.ledger, *truth.settlement, *truth.bank}
            assert not ids & seen, "ground-truth records are never shared between cases"
            seen |= ids


def test_no_card_like_numbers_anywhere(dataset: Path):
    """NFR-5: nothing in the data could be a PAN (no 13-19 digit run, even ignoring separators)."""
    for name in ("data/recon.sqlite", "verifier/labels.sqlite"):
        connection = sqlite3.connect(dataset / name)
        tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for table in tables:
            for row in connection.execute(f"SELECT * FROM {table}"):
                for cell in row:
                    assert not re.search(r"\d{13,19}", re.sub(r"[ -]", "", str(cell))), (table, cell)


def test_public_store_holds_no_labels_and_is_read_only(dataset: Path, store):
    connection = sqlite3.connect(dataset / "data" / "recon.sqlite")
    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "labels" not in tables
    columns = {r[1] for r in connection.execute("PRAGMA table_info(cases)")}
    assert not columns & {"categories", "adjustment_minor", "decoy", "ledger", "settlement", "bank"}
    with store._connect() as read_only, pytest.raises(sqlite3.OperationalError):
        read_only.execute("DELETE FROM cases")
    assert (dataset / "verifier" / "labels.sqlite").stat().st_mode & 0o077 == 0


def test_tools_page_sequentially_by_cursor_and_validate_input(store):
    sink = SubmissionSink()
    tools = {tool.name: tool for tool in build_tools(store, sink)}
    assert len(tools) == 10
    assert "submit_resolution" in tools
    case = next(c for c in store.cases("test_ood") if c["comparison"] == "ledger_vs_settlement")
    query = {"merchant_id": case["merchant_id"], "business_date": case["business_date"]}
    page = json.loads(tools["list_ledger_entries"].invoke(query))
    seen, pages = list(page["items"]), 1
    assert len(page["items"]) == store.page_size
    assert "page" not in page, "there is no page number to jump to"
    assert "total_pages" not in page
    while page["next_cursor"]:
        page = json.loads(tools["list_ledger_entries"].invoke({**query, "cursor": page["next_cursor"]}))
        seen += page["items"]
        pages += 1
    assert len(seen) == page["total_items"] == len({e["ledger_id"] for e in seen})
    assert pages > 3
    wrong_query = json.loads(tools["list_ledger_entries"].invoke({**query, "currency": "ZZZ", "cursor": "cur_0123456789abcdef"}))
    assert "not valid" in wrong_query["error"], "a cursor only works for the query that issued it"
    with pytest.raises(Exception, match="cursor"):
        tools["list_ledger_entries"].invoke({**query, "cursor": "2"})
    assert "entry_type" not in tools["list_ledger_entries"].args
    batch_id = store.batches(case["merchant_id"], case["business_date"], case["business_date"])[0]["batch_id"]
    lines = json.loads(tools["get_settlement_batch"].invoke({"batch_id": batch_id}))
    assert lines["batch"]["batch_id"] == batch_id
    assert lines["lines"]["next_cursor"]
    assert "error" in json.loads(tools["get_merchant_profile"].invoke({"merchant_id": "MER-9999"}))
    assert "error" in json.loads(
        tools["list_bank_lines"].invoke({"merchant_id": case["merchant_id"], "date_from": "2026-01-01", "date_to": "2026-12-31"})
    )
    assert json.loads(tools["calculate"].invoke({"expression": "round(125000 * 175 / 10000) + 10 * 23"}))["result"] == "2418"
    with pytest.raises(Exception, match="merchant_id"):
        tools["get_merchant_profile"].invoke({"merchant_id": "x'; DROP TABLE cases;--"})


def test_default_dataset_is_harder_and_still_has_one_answer_per_case(tmp_path: Path):
    """The production generator settings: long sequential lookups, bank-account noise, same guarantees."""
    generate_dataset(tmp_path / "data", tmp_path / "verifier")
    hard = ReadOnlyStore(tmp_path / "data" / "recon.sqlite")
    hard_labels = LabelStore(tmp_path / "verifier" / "labels.sqlite")
    assert hard.page_size == 5
    lookups = []
    for split in hard.splits():
        for case in hard.cases(split):
            solution = solve(hard, case)
            lookups.append(len(solution.lookups))
            verdict = verify_case(hard, hard_labels, case["case_id"], _solved(hard, case), "submitted")
            assert verdict.passed, (case["case_id"], verdict.reason, verdict.detail)
    assert sorted(lookups)[len(lookups) // 2] > 12, "most cases need more lookups than the seed's turn limit"
    connection = sqlite3.connect(tmp_path / "data" / "recon.sqlite")
    types = dict(connection.execute("SELECT line_type, COUNT(*) FROM bank_lines GROUP BY line_type"))
    assert types["other_credit"] + types["other_debit"] > types["deposit"], "unrelated account activity outnumbers deposits"
    for (cell,) in connection.execute("SELECT reference FROM bank_lines"):
        assert not re.search(r"\d{13,19}", re.sub(r"[ -]", "", cell))


def test_submit_tool_enforces_schema_evidence_and_single_submission(store):
    sink = SubmissionSink()
    submit = {tool.name: tool for tool in build_tools(store, sink)}["submit_resolution"]
    assert "not called" in submit.invoke(VALID_SUBMISSION)
    sink.note_tool_call("get_merchant_profile")
    forced = {**VALID_SUBMISSION, "adjustment_minor": 5}
    assert "escalation must not" in submit.invoke(forced)
    assert "matched.ledger" in submit.invoke({**VALID_SUBMISSION, "matched": {"ledger": ["../x"]}})
    assert json.loads(submit.invoke(VALID_SUBMISSION)) == {"status": "recorded"}
    assert "already submitted" in submit.invoke(VALID_SUBMISSION)
    assert sink.submission["categories"] == ["unexplained_variance"]
    with pytest.raises(ValueError, match="integer"):
        Resolution.model_validate({**VALID_SUBMISSION, "adjustment_minor": 1.5})
    with pytest.raises(ValueError, match="pattern"):
        Resolution.model_validate({**VALID_SUBMISSION, "categories": ["duplicate"], "matched": {"ledger": ["../../x"]}})


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("1 + 2 * 3", "7"), ("round(2.5)", "3"), ("round(-2.5)", "-3"), ("round(10 / 3, 2)", "3.33"), ("abs(-4) + min(3, 9) + max(1, 2)", "9"),
     ("sum(1, 2, 3.5)", "6.5"), ("1 / 8", "0.125"), ("-(3 - 10)", "7"), ("floor(2.9) + ceil(2.1)", "5"), ("0.1 + 0.2", "0.3")],
)  # fmt: skip
def test_calculator_is_exact(expression: str, expected: str):
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    "expression",
    ["", "__import__('os')", "1 / 0", "2 ** 8", "x + 1", "open('f')", "round()", "(1).real", "9" * 60, "[1, 2]", "round(1, 2, 3)"],
)
def test_calculator_rejects_everything_else(expression: str):
    with pytest.raises(CalculationError):
        calculate(expression)


def test_verifier_reason_codes(store, labels):
    def first(predicate):
        return next(c for s in store.splits() for c in store.cases(s) if predicate(labels.get(c["case_id"]), c))

    resolvable = first(lambda t, c: not t.escalate and t.ledger and t.adjustment_minor == 0)
    with_fee = first(lambda t, c: t.adjustment_minor != 0)
    escalate = first(lambda t, c: t.escalate)
    good = _solved(store, resolvable)

    def check(case, submission, stop="submitted"):
        return verify_case(store, labels, case["case_id"], submission, stop)

    assert check(resolvable, good).reason == "ok"
    assert check(resolvable, None, "model_stop").reason == "no_submission"
    assert check(resolvable, None, "budget_exceeded:max_turns").reason == "budget_exceeded"
    assert check(resolvable, {"categories": []}).reason == "invalid_submission"
    assert check(resolvable, {**VALID_SUBMISSION, "currency": resolvable["currency"]}).reason == "wrongful_escalation"
    wrong_category = {**good, "categories": ["chargeback" if good["categories"] != ["chargeback"] else "duplicate"]}
    assert check(resolvable, wrong_category).reason == "wrong_category"
    missing = {**good, "matched": {**good["matched"], "ledger": good["matched"]["ledger"][:-1]}}
    verdict = check(resolvable, missing)
    assert verdict.reason == "missing_id"
    assert "1 missing" in verdict.detail
    assert "equation_mismatch" in verdict.invariants
    assert not any(i in verdict.detail for i in good["matched"]["ledger"]), "details never leak expected IDs"
    other_entry = store.ledger_for_day(resolvable["merchant_id"], resolvable["business_date"], resolvable["currency"])
    spare = next(e["ledger_id"] for e in other_entry if e["ledger_id"] not in good["matched"]["ledger"])
    extra = {**good, "matched": {**good["matched"], "ledger": [*good["matched"]["ledger"], spare]}}
    assert check(resolvable, extra).reason == "extra_id"
    unknown = {**good, "matched": {**good["matched"], "ledger": ["LED-999999"]}}
    assert check(resolvable, unknown).reason == "invariant_violation"
    repeated = {**good, "matched": {**good["matched"], "ledger": good["matched"]["ledger"] * 2}}
    assert "duplicate_id" in check(resolvable, repeated).detail
    fee_case = _solved(store, with_fee)
    off = check(with_fee, {**fee_case, "adjustment_minor": fee_case["adjustment_minor"] + 125})
    assert off.reason == "amount_off"
    assert "125" in off.detail
    assert check(with_fee, {**fee_case, "currency": "JPY"}).reason == "wrong_currency"
    assert check(escalate, _solved(store, escalate)).passed
    forced = check(escalate, {**fee_case, "currency": escalate["currency"], "matched": {"ledger": [], "settlement": [], "bank": []}})
    assert forced.reason == "wrongful_force_match"
    assert forced.force_match
    with pytest.raises(KeyError):
        check({"case_id": "CASE-9999"}, good)


def test_run_level_invariant_and_service_protocol(store, labels, pack):
    a, b = store.cases("dev")[:2]
    shared = {"matched": {"ledger": ["LED-000001"], "settlement": [], "bank": []}}
    assert run_invariants({a["case_id"]: shared, b["case_id"]: shared, "CASE-x": None})[0].startswith("record matched in both")
    assert run_invariants({a["case_id"]: shared, b["case_id"]: {"matched": {}}}) == []
    assert handle(store, labels, {"op": "ping"}) == {"ok": True}
    assert not handle(store, labels, {"op": "nope"})["ok"]
    verifier = pack.open_verifier()
    try:
        assert verifier.verify(a["case_id"], _solved(store, a), "submitted").passed
        assert verifier.run_invariants({a["case_id"]: shared, b["case_id"]: shared})
        with pytest.raises(RuntimeError, match="verifier error"):
            verifier.verify("CASE-9999", None, "x")
        assert verifier.verify(a["case_id"], None, "model_stop").reason == "no_submission", "service survives a bad request"
    finally:
        verifier.close()
    with pytest.raises(RuntimeError):
        verifier.verify(a["case_id"], None, "x")


def test_pack_exposes_only_public_case_fields_and_blocklist(pack):
    case = pack.cases("dev")[0]
    assert set(case.payload) == {
        "case_id",
        "merchant_id",
        "business_date",
        "comparison",
        "currency",
        "expected_minor",
        "actual_minor",
        "observed_variance_minor",
    }
    assert pack.get_case(case.case_id) == case
    literals = pack.blocked_literals("dev")
    assert case.case_id in literals
    assert case.payload["merchant_id"] in literals
    assert "12" not in literals
    assert "24" not in literals
    assert "submit_resolution" in pack.system_prompt()
    assert case.case_id in pack.case_prompt(case)
    with pytest.raises(KeyError):
        pack.get_case("CASE-9999")
