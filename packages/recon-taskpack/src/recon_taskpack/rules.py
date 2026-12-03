"""Reconciliation rules shared by the generator, the verifier and the reference solver.

Money is always an integer number of minor units; intermediate arithmetic uses
``Decimal`` and rounds half-up, so every amount is reproducible to the cent.
"""

from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations
from typing import Any

from recon_taskpack.models import Comparison

BPS = Decimal(10_000)


def round_half_up(value: Decimal) -> int:
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def schedule_fee(line_amounts: list[int], percent_bps: int, fixed_fee_minor: int) -> int:
    """Fee the schedule allows on one batch, charged per settled line.

    Each line pays a percentage of its own amount, rounded half-up to the minor unit,
    plus a fixed fee. Rounding per line means the batch gross alone cannot give the fee.
    """
    return sum(round_half_up(Decimal(amount) * percent_bps / BPS) + fixed_fee_minor for amount in line_amounts)


def fx_expected(net_minor: int, rate: str | Decimal) -> int:
    """Funding amount expected for a batch at the published rate."""
    return round_half_up(Decimal(net_minor) * Decimal(rate))


def fx_tolerance(expected_minor: int, tolerance_bps: int) -> int:
    """Largest absolute conversion difference the rate table tolerates."""
    return round_half_up(Decimal(abs(expected_minor)) * tolerance_bps / BPS)


def add_days(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def subsets_summing_to(amounts: dict[str, int], target: int, max_size: int = 4) -> list[tuple[str, ...]]:
    """Every subset of ``amounts`` (by key, up to ``max_size``) whose values sum to ``target``."""
    keys = sorted(amounts)
    found: list[tuple[str, ...]] = []
    for size in range(1, min(max_size, len(keys)) + 1):
        for combo in combinations(keys, size):
            if sum(amounts[key] for key in combo) == target:
                found.append(combo)
    return found


def ledger_effect(entry: dict[str, Any], comparison: str, business_date: str) -> int:
    """How much of the observed variance a matched ledger entry explains."""
    if entry["entry_type"] in ("refund", "reversal"):
        return int(entry["amount_minor"])  # netted in settlement but absent from expected captures
    if comparison == Comparison.LEDGER_TO_SETTLEMENT and entry["business_date"] == business_date:
        return -int(entry["amount_minor"])  # counted in expected but not settled in this batch
    return 0  # evidence only, e.g. the capture a chargeback refers to


def settlement_effect(batch: dict[str, Any], comparison: str, business_date: str) -> int:
    if comparison == Comparison.SETTLEMENT_TO_BANK and batch["batch_date"] != business_date:
        return int(batch["net_minor"])  # an extra batch funded by the same deposit
    return 0


def bank_effect(line: dict[str, Any], value_date: str) -> int:
    if line["line_type"] == "chargeback_debit":
        return int(line["amount_minor"])
    if line["line_type"] == "deposit" and line["value_date"] != value_date:
        return -int(line["amount_minor"])  # funding for this batch that arrived on another day
    return 0


def explained_amount(
    *,
    comparison: str,
    business_date: str,
    value_date: str,
    ledger: list[dict[str, Any]],
    settlement: list[dict[str, Any]],
    bank: list[dict[str, Any]],
    adjustment_minor: int,
) -> int:
    """Total variance a resolution explains; it must equal the observed variance (FR-10)."""
    return (
        adjustment_minor
        + sum(ledger_effect(entry, comparison, business_date) for entry in ledger)
        + sum(settlement_effect(batch, comparison, business_date) for batch in settlement)
        + sum(bank_effect(line, value_date) for line in bank)
    )
