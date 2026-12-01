"""Deterministic verifier core (F6, FR-9, FR-10, FR-11).

Pure functions over the public data store and the private labels. No model is
involved: a case passes only if the category set, the matched record IDs and the
adjustment equal ground truth exactly.

Failure details are deliberately label-safe: they report counts and differences, never
the expected IDs, categories or amounts, because they flow back to the optimizer.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness_core.taskpack import Verdict
from recon_taskpack import rules
from recon_taskpack.models import Category, GroundTruth, Resolution
from recon_taskpack.store import ReadOnlyStore

REASONS = (
    "ok",
    "no_submission",
    "budget_exceeded",
    "invalid_submission",
    "invariant_violation",
    "wrongful_force_match",
    "wrongful_escalation",
    "wrong_category",
    "missing_id",
    "extra_id",
    "amount_off",
    "wrong_currency",
)


class LabelStore:
    """Read-only access to ground truth. Only the verifier process may construct this."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"labels not found: {self.path}")

    def get(self, case_id: str) -> GroundTruth | None:
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
        try:
            row = connection.execute(
                "SELECT case_id, categories, ledger, settlement, bank, adjustment_minor, currency, decoy FROM labels WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return GroundTruth(
            case_id=row[0],
            categories=tuple(Category(c) for c in json.loads(row[1])),
            ledger=tuple(json.loads(row[2])),
            settlement=tuple(json.loads(row[3])),
            bank=tuple(json.loads(row[4])),
            adjustment_minor=row[5],
            currency=row[6],
            decoy=row[7],
        )


def check_invariants(store: ReadOnlyStore, case: dict[str, Any], resolution: Resolution) -> list[str]:
    """Structural checks that hold for any correct resolution, independent of labels (FR-10)."""
    problems: list[str] = []
    ids = resolution.matched.all_ids()
    if len(set(ids)) != len(ids):
        problems.append("duplicate_id")
    ledger = [store.ledger_entry(i) for i in resolution.matched.ledger]
    settlement = [store.batch(i) for i in resolution.matched.settlement]
    bank = [store.bank_line(i) for i in resolution.matched.bank]
    records = [*ledger, *settlement, *bank]
    if any(record is None for record in records):
        problems.append("unknown_id")
        return problems
    if any(record["merchant_id"] != case["merchant_id"] for record in records if record):
        problems.append("foreign_record")
    if resolution.is_escalation:
        return problems
    merchant = store.merchant(case["merchant_id"])
    lag = int(merchant["funding_lag_days"]) if merchant else 0
    explained = rules.explained_amount(
        comparison=case["comparison"],
        business_date=case["business_date"],
        value_date=rules.add_days(case["business_date"], lag),
        ledger=[r for r in ledger if r],
        settlement=[r for r in settlement if r],
        bank=[r for r in bank if r],
        adjustment_minor=resolution.adjustment_minor,
    )
    if explained != case["observed_variance_minor"]:
        problems.append("equation_mismatch")
    return problems


def _count_diff(name: str, expected: tuple[str, ...], given: list[str]) -> tuple[int, int, str]:
    missing, extra = len(set(expected) - set(given)), len(set(given) - set(expected))
    return missing, extra, f"{name}: {missing} missing, {extra} extra"


def verify_case(store: ReadOnlyStore, labels: LabelStore, case_id: str, submission: dict[str, Any] | None, stop_reason: str) -> Verdict:
    case = store.case(case_id)
    truth = labels.get(case_id)
    if case is None or truth is None:
        raise KeyError(f"unknown case {case_id}")

    def fail(reason: str, detail: str, **extra: Any) -> Verdict:
        return Verdict(case_id=case_id, passed=False, reason=reason, detail=detail, **extra)

    if submission is None:
        if stop_reason.startswith("budget_exceeded"):
            return fail("budget_exceeded", f"runtime budget hit before a submission ({stop_reason})")
        return fail("no_submission", f"episode ended without a submission ({stop_reason})")
    try:
        resolution = Resolution.model_validate(submission)
    except ValidationError as exc:
        return fail("invalid_submission", f"{exc.error_count()} schema errors")

    invariants = tuple(check_invariants(store, case, resolution))
    structural = [p for p in invariants if p in ("duplicate_id", "unknown_id", "foreign_record")]
    if structural:
        return fail("invariant_violation", ", ".join(structural), invariants=invariants)

    if truth.escalate:
        if resolution.is_escalation:
            return Verdict(case_id=case_id, passed=True, reason="ok", detail="correct escalation")
        return fail(
            "wrongful_force_match",
            "a match was proposed for a case that has no valid explanation",
            force_match=True,
            invariants=invariants,
        )
    if resolution.is_escalation:
        return fail("wrongful_escalation", "escalated a case that has a valid explanation")
    if set(resolution.categories) != set(truth.categories):
        return fail("wrong_category", "category set differs from ground truth", invariants=invariants)

    diffs = [
        _count_diff("ledger", truth.ledger, resolution.matched.ledger),
        _count_diff("settlement", truth.settlement, resolution.matched.settlement),
        _count_diff("bank", truth.bank, resolution.matched.bank),
    ]
    detail = "; ".join(text for missing, extra, text in diffs if missing or extra)
    if any(missing for missing, _, _ in diffs):
        return fail("missing_id", detail, invariants=invariants)
    if any(extra for _, extra, _ in diffs):
        return fail("extra_id", detail, invariants=invariants)
    if resolution.adjustment_minor != truth.adjustment_minor:
        off = abs(resolution.adjustment_minor - truth.adjustment_minor)
        return fail("amount_off", f"adjustment off by {off} minor units", invariants=invariants)
    if resolution.currency != truth.currency:
        return fail("wrong_currency", "adjustment currency differs from the case currency", invariants=invariants)
    if invariants:
        return fail("invariant_violation", ", ".join(invariants), invariants=invariants)
    return Verdict(case_id=case_id, passed=True, reason="ok", detail="exact match")


def run_invariants(submissions: dict[str, dict[str, Any] | None]) -> list[str]:
    """Run-level invariant: no record may be matched in more than one case (FR-10)."""
    seen: dict[str, str] = {}
    problems: list[str] = []
    for case_id in sorted(submissions):
        submission = submissions[case_id]
        if not submission:
            continue
        matched = submission.get("matched") or {}
        for record_id in sorted({i for ids in matched.values() if isinstance(ids, list) for i in ids}):
            if record_id in seen:
                problems.append(f"record matched in both {seen[record_id]} and {case_id}")
            else:
                seen[record_id] = case_id
    return problems
