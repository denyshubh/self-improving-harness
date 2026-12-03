"""Public reconciliation data store.

One SQLite file holds merchants, the three record sets, reference tables and the
public half of every case. Agent tools reach it only through :class:`ReadOnlyStore`,
which opens the file in SQLite read-only mode, so no tool can write to it (FR-4).
Ground-truth labels are never stored here.
"""

import hashlib
import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DATA_FILENAME = "recon.sqlite"
LABELS_FILENAME = "labels.sqlite"

SCHEMA = """
CREATE TABLE merchants (
    merchant_id TEXT PRIMARY KEY, mcc TEXT NOT NULL, transaction_currencies TEXT NOT NULL,
    funding_currency TEXT NOT NULL, fee_plan_id TEXT NOT NULL, fee_settlement TEXT NOT NULL,
    cutoff_time_utc TEXT NOT NULL, funding_lag_days INTEGER NOT NULL, volume_tier TEXT NOT NULL);
CREATE TABLE fee_plans (fee_plan_id TEXT PRIMARY KEY, percent_bps INTEGER NOT NULL, fixed_fee_minor INTEGER NOT NULL);
CREATE TABLE fx_rates (
    rate_date TEXT NOT NULL, base_currency TEXT NOT NULL, quote_currency TEXT NOT NULL,
    rate TEXT NOT NULL, tolerance_bps INTEGER NOT NULL, PRIMARY KEY (rate_date, base_currency, quote_currency));
CREATE TABLE ledger (
    ledger_id TEXT PRIMARY KEY, merchant_id TEXT NOT NULL, business_date TEXT NOT NULL, posted_at TEXT NOT NULL,
    entry_type TEXT NOT NULL, amount_minor INTEGER NOT NULL, currency TEXT NOT NULL, auth_ref TEXT NOT NULL);
CREATE INDEX ledger_by_day ON ledger (merchant_id, business_date, posted_at, ledger_id);
CREATE TABLE settlement_batches (
    batch_id TEXT PRIMARY KEY, merchant_id TEXT NOT NULL, batch_date TEXT NOT NULL, currency TEXT NOT NULL,
    gross_minor INTEGER NOT NULL, fee_minor INTEGER NOT NULL, net_minor INTEGER NOT NULL,
    line_count INTEGER NOT NULL, funding_currency TEXT NOT NULL);
CREATE INDEX batches_by_day ON settlement_batches (merchant_id, batch_date);
CREATE TABLE settlement_lines (
    batch_id TEXT NOT NULL, line_no INTEGER NOT NULL, ledger_id TEXT NOT NULL, amount_minor INTEGER NOT NULL,
    PRIMARY KEY (batch_id, line_no));
CREATE INDEX lines_by_ledger ON settlement_lines (ledger_id);
CREATE TABLE bank_lines (
    bank_line_id TEXT PRIMARY KEY, merchant_id TEXT NOT NULL, value_date TEXT NOT NULL, amount_minor INTEGER NOT NULL,
    currency TEXT NOT NULL, line_type TEXT NOT NULL, reference TEXT NOT NULL);
CREATE INDEX bank_by_day ON bank_lines (merchant_id, value_date, bank_line_id);
CREATE TABLE cases (
    case_id TEXT PRIMARY KEY, split TEXT NOT NULL, merchant_id TEXT NOT NULL, business_date TEXT NOT NULL,
    comparison TEXT NOT NULL, currency TEXT NOT NULL, expected_minor INTEGER NOT NULL,
    actual_minor INTEGER NOT NULL, observed_variance_minor INTEGER NOT NULL);
CREATE TABLE manifest (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

LABELS_SCHEMA = """
CREATE TABLE labels (
    case_id TEXT PRIMARY KEY, categories TEXT NOT NULL, ledger TEXT NOT NULL, settlement TEXT NOT NULL,
    bank TEXT NOT NULL, adjustment_minor INTEGER NOT NULL, currency TEXT NOT NULL, decoy TEXT);
"""

MAX_PAGE_SIZE = 50
ACQUIRER_LINE_TYPES = ("deposit", "chargeback_debit")


class InvalidCursor(ValueError):
    """A paging cursor that does not belong to the query it was sent with."""


def page_cursor(scope: str, page: int) -> str:
    """Opaque cursor for a page of a query. It cannot be guessed from a page number."""
    return "cur_" + hashlib.sha256(f"{scope}|{page}".encode()).hexdigest()[:16]


def ledger_scope(merchant_id: str, business_date: str, currency: str | None) -> str:
    return f"ledger|{merchant_id}|{business_date}|{currency or ''}"


def lines_scope(batch_id: str) -> str:
    return f"lines|{batch_id}"


def bank_scope(merchant_id: str, date_from: str, date_to: str) -> str:
    return f"bank|{merchant_id}|{date_from}|{date_to}"


class ReadOnlyStore:
    """Read-only, paged access to the public data. Safe to share across threads."""

    def __init__(self, path: Path, page_size: int = 5) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"data store not found: {self.path}")
        self.page_size = max(1, min(page_size, MAX_PAGE_SIZE))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def _rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(sql, params)]

    def _one(self, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
        rows = self._rows(sql, params)
        return rows[0] if rows else None

    def _page(self, sql: str, params: tuple[Any, ...], cursor: str | None, scope: str) -> dict[str, Any]:
        """One page of a query. Pages are reached only by following ``next_cursor``."""
        with self._connect() as connection:
            total = connection.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]  # noqa: S608
            total_pages = max(1, math.ceil(total / self.page_size))
            page = 1
            if cursor:
                page = next((p for p in range(2, total_pages + 1) if page_cursor(scope, p) == cursor), 0)
                if not page:
                    raise InvalidCursor("cursor is not valid for this query; start again without a cursor")
            rows = connection.execute(
                f"{sql} LIMIT ? OFFSET ?",
                (*params, self.page_size, (page - 1) * self.page_size),
            )
            items = [dict(row) for row in rows]
        return {
            "items": items,
            "total_items": total,
            "next_cursor": page_cursor(scope, page + 1) if page < total_pages else None,
        }

    def cursors(self, scope: str, total_items: int) -> list[str | None]:
        """Cursor for every page of a query, first page first. For the solver and simulation."""
        pages = max(1, math.ceil(total_items / self.page_size))
        return [None, *(page_cursor(scope, p) for p in range(2, pages + 1))]

    def manifest(self) -> dict[str, Any]:
        return {row["key"]: json.loads(row["value"]) for row in self._rows("SELECT key, value FROM manifest")}

    def merchant(self, merchant_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM merchants WHERE merchant_id = ?", (merchant_id,))
        if row:
            row["transaction_currencies"] = json.loads(row["transaction_currencies"])
        return row

    def fee_plan(self, fee_plan_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM fee_plans WHERE fee_plan_id = ?", (fee_plan_id,))

    def fx_rate(self, rate_date: str, base: str, quote: str) -> dict[str, Any] | None:
        return self._one(
            "SELECT * FROM fx_rates WHERE rate_date = ? AND base_currency = ? AND quote_currency = ?",
            (rate_date, base, quote),
        )

    def ledger_entry(self, ledger_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM ledger WHERE ledger_id = ?", (ledger_id,))

    def ledger_page(self, merchant_id: str, business_date: str, cursor: str | None, currency: str | None) -> dict[str, Any]:
        sql = "SELECT * FROM ledger WHERE merchant_id = ? AND business_date = ?"
        params: tuple[Any, ...] = (merchant_id, business_date)
        if currency:
            sql, params = sql + " AND currency = ?", (*params, currency)
        return self._page(sql + " ORDER BY posted_at, ledger_id", params, cursor, ledger_scope(merchant_id, business_date, currency))

    def ledger_for_day(self, merchant_id: str, business_date: str, currency: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM ledger WHERE merchant_id = ? AND business_date = ? AND currency = ? ORDER BY posted_at, ledger_id",
            (merchant_id, business_date, currency),
        )

    def batch(self, batch_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM settlement_batches WHERE batch_id = ?", (batch_id,))

    def batches(self, merchant_id: str, date_from: str, date_to: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM settlement_batches WHERE merchant_id = ? AND batch_date BETWEEN ? AND ? ORDER BY batch_date, batch_id LIMIT 60",
            (merchant_id, date_from, date_to),
        )

    def batch_lines_page(self, batch_id: str, cursor: str | None) -> dict[str, Any]:
        return self._page(
            "SELECT line_no, ledger_id, amount_minor FROM settlement_lines WHERE batch_id = ? ORDER BY line_no",
            (batch_id,),
            cursor,
            lines_scope(batch_id),
        )

    def batch_lines(self, batch_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT line_no, ledger_id, amount_minor FROM settlement_lines WHERE batch_id = ? ORDER BY line_no",
            (batch_id,),
        )

    def settlement_of(self, ledger_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT l.batch_id, b.batch_date, l.amount_minor FROM settlement_lines l "
            "JOIN settlement_batches b ON b.batch_id = l.batch_id WHERE l.ledger_id = ? ORDER BY b.batch_date",
            (ledger_id,),
        )

    def bank_line(self, bank_line_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM bank_lines WHERE bank_line_id = ?", (bank_line_id,))

    def bank_page(self, merchant_id: str, date_from: str, date_to: str, cursor: str | None) -> dict[str, Any]:
        return self._page(
            "SELECT * FROM bank_lines WHERE merchant_id = ? AND value_date BETWEEN ? AND ? ORDER BY value_date, bank_line_id",
            (merchant_id, date_from, date_to),
            cursor,
            bank_scope(merchant_id, date_from, date_to),
        )

    def bank_lines(self, merchant_id: str, date_from: str, date_to: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM bank_lines WHERE merchant_id = ? AND value_date BETWEEN ? AND ? ORDER BY value_date, bank_line_id",
            (merchant_id, date_from, date_to),
        )

    def case(self, case_id: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM cases WHERE case_id = ?", (case_id,))

    def cases(self, split: str) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM cases WHERE split = ? ORDER BY case_id", (split,))

    def splits(self) -> list[str]:
        return [row["split"] for row in self._rows("SELECT DISTINCT split FROM cases ORDER BY split")]
