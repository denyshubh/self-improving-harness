"""The recon tool pack (F2): read-only lookups, an exact calculator and ``submit_resolution``.

Every lookup goes through :class:`ReadOnlyStore`, returns compact JSON, is paged and
is capped in size (FR-4). Domain errors come back as ``{"error": ...}`` so the agent
can recover; nothing here can write to the data store.
"""

import json
from datetime import date
from typing import Annotated, Any

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from harness_core.taskpack import SubmissionSink
from recon_taskpack.calculator import CalculationError, calculate
from recon_taskpack.models import Resolution
from recon_taskpack.store import InvalidCursor, ReadOnlyStore

SUBMIT_TOOL = "submit_resolution"
MAX_OUTPUT_CHARS = 6_000
MAX_DATE_RANGE_DAYS = 14

Id = Annotated[str, StringConstraints(min_length=3, max_length=24, pattern=r"^[A-Z]+-[0-9A-Z]+$")]
IsoDate = Annotated[str, StringConstraints(pattern=r"^\d{4}-\d{2}-\d{2}$")]
Code = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]
Cursor = Annotated[str, StringConstraints(pattern=r"^cur_[0-9a-f]{16}$")]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MerchantArgs(_Args):
    merchant_id: Id


class LedgerListArgs(_Args):
    merchant_id: Id
    business_date: IsoDate
    cursor: Cursor | None = Field(default=None, description="next_cursor from the previous page; omit for the first page.")
    currency: Code | None = None


class LedgerGetArgs(_Args):
    ledger_id: Id


class BatchListArgs(_Args):
    merchant_id: Id
    date_from: IsoDate
    date_to: IsoDate


class BatchGetArgs(_Args):
    batch_id: Id
    cursor: Cursor | None = Field(default=None, description="next_cursor from the previous page; omit for the first page.")


class BankListArgs(_Args):
    merchant_id: Id
    date_from: IsoDate
    date_to: IsoDate
    cursor: Cursor | None = Field(default=None, description="next_cursor from the previous page; omit for the first page.")


class FeeArgs(_Args):
    fee_plan_id: Id


class FxArgs(_Args):
    rate_date: IsoDate
    base_currency: Code
    quote_currency: Code


class CalcArgs(_Args):
    expression: str = Field(min_length=1, max_length=8_000, description="Arithmetic, e.g. round(125000 * 175 / 10000) + 10 * 23")


# The submit tool advertises the Resolution schema but validates inside the tool, so the
# agent receives every validation problem as a readable tool result it can act on.
SUBMIT_SCHEMA: dict[str, Any] = Resolution.model_json_schema()


def _dump(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, separators=(",", ":"), sort_keys=False)
    if len(text) > MAX_OUTPUT_CHARS:
        return json.dumps({"error": "result too large; request a narrower range"})
    return text


def _error(message: str) -> str:
    return json.dumps({"error": message})


def _range_error(date_from: str, date_to: str) -> str | None:
    try:
        span = (date.fromisoformat(date_to) - date.fromisoformat(date_from)).days
    except ValueError:
        return "dates must be valid ISO dates (YYYY-MM-DD)"
    if span < 0:
        return "date_from must not be after date_to"
    if span > MAX_DATE_RANGE_DAYS:
        return f"date range is limited to {MAX_DATE_RANGE_DAYS} days"
    return None


def build_tools(store: ReadOnlyStore, sink: SubmissionSink) -> list[BaseTool]:
    def get_merchant_profile(merchant_id: str) -> str:
        row = store.merchant(merchant_id)
        return _dump(row) if row else _error(f"merchant {merchant_id} not found")

    def list_ledger_entries(merchant_id: str, business_date: str, cursor: str | None = None, currency: str | None = None) -> str:
        try:
            return _dump(store.ledger_page(merchant_id, business_date, cursor, currency))
        except InvalidCursor as exc:
            return _error(str(exc))

    def get_ledger_entry(ledger_id: str) -> str:
        row = store.ledger_entry(ledger_id)
        if not row:
            return _error(f"ledger entry {ledger_id} not found")
        row["settled_in"] = store.settlement_of(ledger_id)
        return _dump(row)

    def list_settlement_batches(merchant_id: str, date_from: str, date_to: str) -> str:
        if problem := _range_error(date_from, date_to):
            return _error(problem)
        return _dump({"items": store.batches(merchant_id, date_from, date_to)})

    def get_settlement_batch(batch_id: str, cursor: str | None = None) -> str:
        batch = store.batch(batch_id)
        if not batch:
            return _error(f"settlement batch {batch_id} not found")
        try:
            return _dump({"batch": batch, "lines": store.batch_lines_page(batch_id, cursor)})
        except InvalidCursor as exc:
            return _error(str(exc))

    def list_bank_lines(merchant_id: str, date_from: str, date_to: str, cursor: str | None = None) -> str:
        if problem := _range_error(date_from, date_to):
            return _error(problem)
        try:
            return _dump(store.bank_page(merchant_id, date_from, date_to, cursor))
        except InvalidCursor as exc:
            return _error(str(exc))

    def get_fee_schedule(fee_plan_id: str) -> str:
        row = store.fee_plan(fee_plan_id)
        if not row:
            return _error(f"fee plan {fee_plan_id} not found")
        row["formula"] = "batch fee = sum over every settled line of (round(line amount_minor * percent_bps / 10000) + fixed_fee_minor)"
        return _dump(row)

    def get_fx_rate(rate_date: str, base_currency: str, quote_currency: str) -> str:
        row = store.fx_rate(rate_date, base_currency, quote_currency)
        if not row:
            return _error(f"no {base_currency}/{quote_currency} rate published for {rate_date}")
        row["formula"] = (
            "expected funding = round(batch net_minor * rate); tolerance = round(abs(expected funding) * tolerance_bps / 10000)"
        )
        return _dump(row)

    def calculate_tool(expression: str) -> str:
        try:
            return _dump({"expression": expression, "result": calculate(expression)})
        except CalculationError as exc:
            return _error(str(exc))

    def submit_resolution(**kwargs: Any) -> str:
        try:
            resolution = Resolution.model_validate(kwargs)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:6])
            return _error(f"resolution rejected, fix and resubmit: {problems}")
        called = set(sink.tools_called)
        uncited = sorted({e.tool for e in resolution.evidence} - called)
        if uncited:
            return _error(f"evidence cites tools that were not called in this case: {uncited}")
        if not sink.accept(resolution.model_dump(mode="json")):
            return _error("a resolution was already submitted for this case")
        return json.dumps({"status": "recorded"})

    def tool(func: Any, name: str, description: str, schema: type[BaseModel] | dict[str, Any]) -> BaseTool:
        return StructuredTool.from_function(func=func, name=name, description=description, args_schema=schema)

    return [
        tool(get_merchant_profile, "get_merchant_profile",
             "Merchant profile: currencies, fee plan, whether fees are netted in settlement, cut-off time, funding lag.",
             MerchantArgs),
        tool(list_ledger_entries, "list_ledger_entries",
             "Ledger entries (captures, refunds, reversals) for a merchant and business date, one page at a time. Follow next_cursor until it is null.", LedgerListArgs),
        tool(get_ledger_entry, "get_ledger_entry",
             "One ledger entry by ID, including the settlement batch(es) it was settled in, if any.", LedgerGetArgs),
        tool(list_settlement_batches, "list_settlement_batches",
             "Settlement batch summaries (gross, fee, net, line count) for a merchant and date range.", BatchListArgs),
        tool(get_settlement_batch, "get_settlement_batch",
             "One settlement batch with its lines (ledger ID and settled amount), one page at a time. Follow next_cursor until it is null.", BatchGetArgs),
        tool(list_bank_lines, "list_bank_lines",
             "Bank statement lines for a merchant and value-date range, one page at a time. Follow next_cursor until it is null.",
             BankListArgs),
        tool(get_fee_schedule, "get_fee_schedule", "Fee schedule and fee formula for a fee plan.", FeeArgs),
        tool(get_fx_rate, "get_fx_rate",
             "Published FX rate and tolerance for a date and currency pair, with the conversion formula.", FxArgs),
        tool(calculate_tool, "calculate",
             "Exact decimal arithmetic. Use this for every amount; never compute money in your head.", CalcArgs),
        tool(submit_resolution, SUBMIT_TOOL,
             "Submit the single final resolution (or escalation) for this case. Ends the case.", SUBMIT_SCHEMA),
    ]  # fmt: skip
