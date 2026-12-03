"""Reference solver: resolves a case from public data alone, by rule.

This is test and simulation infrastructure, not part of the agent. It proves every
generated case has exactly one answer derivable without labels (the generator and
the solver are written independently and must agree), and it drives the offline
simulated analyst. It records the lookups it needed so the simulation can replay a
realistic tool sequence.
"""

from dataclasses import dataclass, field
from typing import Any

from recon_taskpack import rules
from recon_taskpack.models import Category, Comparison
from recon_taskpack.store import ACQUIRER_LINE_TYPES, ReadOnlyStore, bank_scope, ledger_scope, lines_scope


@dataclass
class Solution:
    categories: list[str] = field(default_factory=list)
    ledger: list[str] = field(default_factory=list)
    settlement: list[str] = field(default_factory=list)
    bank: list[str] = field(default_factory=list)
    adjustment_minor: int = 0
    lookups: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def escalate(self, why: str) -> Solution:
        self.categories, self.ledger, self.settlement, self.bank = [Category.UNEXPLAINED.value], [], [], []
        self.adjustment_minor = 0
        self.notes.append(why)
        return self

    def add(self, category: Category) -> None:
        if category.value not in self.categories:
            self.categories.append(category.value)

    def finish(self) -> Solution:
        self.categories.sort()
        self.ledger = sorted(set(self.ledger))
        self.settlement = sorted(set(self.settlement))
        self.bank = sorted(set(self.bank))
        return self


def _paged(args: dict[str, Any], cursor: str | None) -> dict[str, Any]:
    return {**args, "cursor": cursor} if cursor else args


def solve(store: ReadOnlyStore, case: dict[str, Any]) -> Solution:
    merchant_id, day, currency = case["merchant_id"], case["business_date"], case["currency"]
    variance = int(case["observed_variance_minor"])
    solution = Solution()
    look = solution.lookups
    merchant = store.merchant(merchant_id)
    assert merchant is not None
    look.append(("get_merchant_profile", {"merchant_id": merchant_id}))
    window_end = rules.add_days(day, 3)
    batches = list(store.batches(merchant_id, rules.add_days(day, -2), window_end))
    look.append(("list_settlement_batches", {"merchant_id": merchant_id, "date_from": rules.add_days(day, -2), "date_to": window_end}))

    if case["comparison"] == Comparison.LEDGER_TO_SETTLEMENT:
        return _solve_ledger(store, solution, merchant, batches, day, currency, variance).finish()
    return _solve_bank(store, solution, merchant, batches, day, currency, variance).finish()


def _solve_ledger(store, solution: Solution, merchant, batches, day: str, currency: str, variance: int) -> Solution:
    look = solution.lookups
    todays = [b for b in batches if b["batch_date"] == day and b["currency"] == currency]
    if len(todays) != 1:
        return solution.escalate("no single settlement batch for the business date")
    batch = todays[0]
    entries = store.ledger_for_day(merchant["merchant_id"], day, currency)
    all_entries = store.ledger_page(merchant["merchant_id"], day, None, None)["total_items"]
    for cursor in store.cursors(ledger_scope(merchant["merchant_id"], day, None), all_entries):
        look.append(("list_ledger_entries", _paged({"merchant_id": merchant["merchant_id"], "business_date": day}, cursor)))
    lines = store.batch_lines(batch["batch_id"])
    for cursor in store.cursors(lines_scope(batch["batch_id"]), len(lines)):
        look.append(("get_settlement_batch", _paged({"batch_id": batch["batch_id"]}, cursor)))
    settled = {line["ledger_id"]: line["amount_minor"] for line in lines}
    remaining = variance

    refunds = [e for e in entries if e["entry_type"] in ("refund", "reversal")]
    if refunds:
        if any(settled.get(e["ledger_id"]) != e["amount_minor"] for e in refunds):
            return solution.escalate("refund is not netted in the batch")
        solution.add(Category.REFUND_NETTING)
        solution.ledger += [e["ledger_id"] for e in refunds]
        solution.settlement.append(batch["batch_id"])
        remaining -= sum(e["amount_minor"] for e in refunds)

    captures = [e for e in entries if e["entry_type"] == "capture"]
    if any(settled[e["ledger_id"]] != e["amount_minor"] for e in captures if e["ledger_id"] in settled):
        return solution.escalate("a settled amount differs from the ledger amount")
    unsettled = [e for e in captures if e["ledger_id"] not in settled]
    first_seen: dict[tuple[str, int], dict[str, Any]] = {}
    for entry in captures:
        first_seen.setdefault((entry["auth_ref"], entry["amount_minor"]), entry)
    duplicates = [e for e in unsettled if first_seen[(e["auth_ref"], e["amount_minor"])]["ledger_id"] != e["ledger_id"]]
    if duplicates:
        solution.add(Category.DUPLICATE)
        solution.ledger += [e["ledger_id"] for e in duplicates]
        remaining += sum(e["amount_minor"] for e in duplicates)

    duplicate_ids = {e["ledger_id"] for e in duplicates}
    late = [e for e in unsettled if e["ledger_id"] not in duplicate_ids]
    if late:
        cutoff = f"{day}T{merchant['cutoff_time_utc']}:00Z"
        homes: set[str] = set()
        for entry in late:
            look.append(("get_ledger_entry", {"ledger_id": entry["ledger_id"]}))
            found = store.settlement_of(entry["ledger_id"])
            if entry["posted_at"] <= cutoff or len(found) != 1 or not day < found[0]["batch_date"] <= rules.add_days(day, 2):
                return solution.escalate("an unsettled capture is not explained by the cut-off rule")
            if found[0]["amount_minor"] != entry["amount_minor"]:
                return solution.escalate("late capture settled for a different amount")
            homes.add(found[0]["batch_id"])
        solution.add(Category.TIMING_CUTOFF)
        solution.ledger += [e["ledger_id"] for e in late]
        solution.settlement += sorted(homes)
        remaining += sum(e["amount_minor"] for e in late)

    if merchant["fee_settlement"] == "net":
        plan = store.fee_plan(merchant["fee_plan_id"])
        look.append(("get_fee_schedule", {"fee_plan_id": merchant["fee_plan_id"]}))
        assert plan is not None
        amounts = [line["amount_minor"] for line in lines]
        terms = ", ".join(f"round({amount} * {plan['percent_bps']} / 10000)" for amount in amounts)
        look.append(("calculate", {"expression": f"sum({terms}) + {plan['fixed_fee_minor']} * {len(amounts)}"}))
        fee = rules.schedule_fee(amounts, plan["percent_bps"], plan["fixed_fee_minor"])
        if batch["fee_minor"] != fee:
            return solution.escalate("batch fee does not match the fee schedule")
        if fee:
            solution.add(Category.FEE_NETTING)
            solution.settlement.append(batch["batch_id"])
            solution.adjustment_minor -= fee
            remaining += fee
    elif batch["fee_minor"]:
        return solution.escalate("fees deducted for a merchant that is not net-settled")

    look.append(("calculate", {"expression": f"{variance} - ({variance - remaining})"}))
    if remaining != 0 or not solution.categories:
        return solution.escalate("variance is not fully explained")
    return solution


def _solve_bank(store, solution: Solution, merchant, batches, day: str, currency: str, variance: int) -> Solution:
    look = solution.lookups
    merchant_id, lag = merchant["merchant_id"], int(merchant["funding_lag_days"])
    value_date = rules.add_days(day, lag)
    todays = [b for b in batches if b["batch_date"] == day and b["funding_currency"] == currency]
    if len(todays) != 1:
        return solution.escalate("no single settlement batch for the business date")
    batch = todays[0]
    date_from, date_to = rules.add_days(value_date, -2), rules.add_days(value_date, 3)
    lines = [
        line
        for line in store.bank_lines(merchant_id, date_from, date_to)
        if line["currency"] == currency and line["line_type"] in ACQUIRER_LINE_TYPES
    ]
    total_lines = store.bank_page(merchant_id, date_from, date_to, None)["total_items"]
    for cursor in store.cursors(bank_scope(merchant_id, date_from, date_to), total_lines):
        look.append(("list_bank_lines", _paged({"merchant_id": merchant_id, "date_from": date_from, "date_to": date_to}, cursor)))
    on_value_date = [line for line in lines if line["value_date"] == value_date]
    deposits = [line for line in on_value_date if line["line_type"] == "deposit"]

    if batch["currency"] != batch["funding_currency"]:
        rate = store.fx_rate(day, batch["currency"], batch["funding_currency"])
        look.append(("get_fx_rate", {"rate_date": day, "base_currency": batch["currency"], "quote_currency": batch["funding_currency"]}))
        if rate is None or len(on_value_date) != 1 or len(deposits) != 1:
            return solution.escalate("cross-currency funding cannot be tied to one deposit")
        expected = rules.fx_expected(batch["net_minor"], rate["rate"])
        look.append(("calculate", {"expression": f"round({batch['net_minor']} * {rate['rate']})"}))
        look.append(("calculate", {"expression": f"round(abs({expected}) * {rate['tolerance_bps']} / 10000)"}))
        difference = deposits[0]["amount_minor"] - expected
        if difference != variance or abs(difference) > rules.fx_tolerance(expected, rate["tolerance_bps"]):
            return solution.escalate("conversion difference is outside tolerance")
        solution.add(Category.FX_CONVERSION)
        solution.settlement.append(batch["batch_id"])
        solution.bank.append(deposits[0]["bank_line_id"])
        solution.adjustment_minor = difference
        return solution

    remaining = variance
    for debit in (line for line in on_value_date if line["line_type"] == "chargeback_debit"):
        ledger_id = debit["reference"].split()[-1]
        original = store.ledger_entry(ledger_id)
        look.append(("get_ledger_entry", {"ledger_id": ledger_id}))
        if (
            original is None
            or original["merchant_id"] != merchant_id
            or original["entry_type"] != "capture"
            or original["amount_minor"] != -debit["amount_minor"]
        ):
            return solution.escalate("chargeback debit does not match the referenced capture")
        solution.add(Category.CHARGEBACK)
        solution.bank.append(debit["bank_line_id"])
        solution.ledger.append(ledger_id)
        remaining -= debit["amount_minor"]

    funded = sum(line["amount_minor"] for line in deposits)
    surplus = funded - batch["net_minor"]
    if surplus > 0:
        funded_dates = {line["value_date"] for line in lines if line["line_type"] == "deposit"}
        earlier = {
            b["batch_id"]: b["net_minor"]
            for b in batches
            if b["funding_currency"] == currency
            and rules.add_days(day, -2) <= b["batch_date"] < day
            and rules.add_days(b["batch_date"], lag) not in funded_dates
        }
        groups = rules.subsets_summing_to(earlier, surplus)
        if len(groups) != 1 or len(deposits) != 1:
            return solution.escalate("surplus funding does not match unfunded earlier batches")
        solution.add(Category.SPLIT_DEPOSIT)
        solution.settlement += [batch["batch_id"], *groups[0]]
        solution.bank.append(deposits[0]["bank_line_id"])
        remaining -= surplus
    elif surplus < 0:
        later = {
            line["bank_line_id"]: line["amount_minor"]
            for line in lines
            if line["line_type"] == "deposit" and value_date < line["value_date"] <= rules.add_days(value_date, 3)
        }
        groups = rules.subsets_summing_to(later, -surplus)
        if len(groups) != 1 or not deposits:
            return solution.escalate("shortfall is not covered by later deposits")
        solution.add(Category.SPLIT_DEPOSIT)
        solution.settlement.append(batch["batch_id"])
        solution.bank += [*(line["bank_line_id"] for line in deposits), *groups[0]]
        remaining -= surplus

    look.append(("calculate", {"expression": f"{variance} - ({variance - remaining})"}))
    if remaining != 0 or not solution.categories:
        return solution.escalate("variance is not fully explained")
    return solution
