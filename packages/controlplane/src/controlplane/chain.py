"""Append-only, hash-chained SQLite tables (NFR-2).

Every row stores the SHA-256 of the previous row's hash plus its own content, so any
edit, reorder or mid-table deletion is detectable by :meth:`ChainedTable.verify`.
Database triggers also reject ``UPDATE`` and ``DELETE`` outright, so honest code
cannot rewrite history by accident. Truncating the tail is the one thing a chain
cannot see on its own: anchor :meth:`ChainedTable.head` somewhere else (each
evolution run records it) to detect that too.
"""

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


class ChainBroken(RuntimeError):
    """The table no longer matches its hash chain."""


@dataclass(frozen=True)
class Row:
    seq: int
    ts: str
    values: dict[str, Any]
    payload: dict[str, Any]
    hash: str


@dataclass(frozen=True)
class ChainReport:
    ok: bool
    rows: int
    head: str
    first_bad_seq: int | None = None


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _row_hash(prev: str, seq: int, ts: str, values: list[Any], payload: str) -> str:
    material = canonical([prev, seq, ts, values]) + "\n" + payload
    return hashlib.sha256(material.encode()).hexdigest()


class ChainedTable:
    """One append-only table with a few indexed scalar columns and a JSON payload."""

    def __init__(self, path: Path, table: str, columns: tuple[str, ...]) -> None:
        if not _NAME.match(table) or not all(_NAME.match(c) for c in columns):
            raise ValueError("table and column names must be simple identifiers")
        self.path, self.table, self.columns = Path(path), table, columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cols = "".join(f", {c}" for c in columns)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    seq INTEGER PRIMARY KEY, ts TEXT NOT NULL{cols},
                    payload TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS {table}_no_update BEFORE UPDATE ON {table}
                    BEGIN SELECT RAISE(ABORT, 'append-only table'); END;
                CREATE TRIGGER IF NOT EXISTS {table}_no_delete BEFORE DELETE ON {table}
                    BEGIN SELECT RAISE(ABORT, 'append-only table'); END;
                """
            )
            for column in columns:
                connection.execute(f"CREATE INDEX IF NOT EXISTS {table}_{column} ON {table} ({column})")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            yield connection
        finally:
            connection.close()

    def append(self, values: dict[str, Any], payload: dict[str, Any]) -> Row:
        unknown = set(values) - set(self.columns)
        if unknown:
            raise ValueError(f"unknown columns {sorted(unknown)}")
        ordered = [values.get(column) for column in self.columns]
        body = canonical(payload)
        ts = datetime.now(UTC).isoformat(timespec="milliseconds")
        marks = ",".join("?" * (len(self.columns) + 5))
        cols = "".join(f", {c}" for c in self.columns)
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                last = connection.execute(f"SELECT seq, hash FROM {self.table} ORDER BY seq DESC LIMIT 1").fetchone()  # noqa: S608
                seq, prev = (last[0] + 1, last[1]) if last else (1, GENESIS)
                digest = _row_hash(prev, seq, ts, ordered, body)
                connection.execute(
                    f"INSERT INTO {self.table} (seq, ts{cols}, payload, prev_hash, hash) VALUES ({marks})",  # noqa: S608
                    (seq, ts, *ordered, body, prev, digest),
                )
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        return Row(seq, ts, dict(zip(self.columns, ordered, strict=True)), payload, digest)

    def query(self, where: dict[str, Any] | None = None, *, newest_first: bool = False, limit: int | None = None) -> list[Row]:
        where = where or {}
        unknown = set(where) - set(self.columns) - {"seq"}
        if unknown:
            raise ValueError(f"unknown columns {sorted(unknown)}")
        clause = " AND ".join(f"{column} = ?" for column in where) or "1=1"
        cols = "".join(f", {c}" for c in self.columns)
        sql = f"SELECT seq, ts{cols}, payload, hash FROM {self.table} WHERE {clause} ORDER BY seq"  # noqa: S608
        if newest_first:
            sql += " DESC"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self._connect() as connection:
            rows = connection.execute(sql, tuple(where.values())).fetchall()
        width = len(self.columns)
        return [
            Row(r[0], r[1], dict(zip(self.columns, r[2 : 2 + width], strict=True)), json.loads(r[2 + width]), r[3 + width]) for r in rows
        ]

    def project(
        self, fields: tuple[str, ...], where: dict[str, Any] | None = None, *, after_seq: int = 0, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Rows after ``after_seq`` as dicts of the indexed columns plus the named top-level
        payload fields, read with ``json_extract`` so large payloads are never loaded."""
        where = where or {}
        unknown = set(where) - set(self.columns)
        if unknown or not all(_NAME.match(name) for name in fields):
            raise ValueError(f"unknown columns {sorted(unknown)} or invalid field names")
        clause = "".join(f" AND {column} = ?" for column in where)
        cols = "".join(f", {c}" for c in self.columns)
        extracts = "".join(f", json_extract(payload, '$.{name}')" for name in fields)
        sql = f"SELECT seq, ts{cols}{extracts} FROM {self.table} WHERE seq > ?{clause} ORDER BY seq"  # noqa: S608
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        with self._connect() as connection:
            rows = connection.execute(sql, (int(after_seq), *where.values())).fetchall()
        names = ("seq", "ts", *self.columns, *fields)
        return [dict(zip(names, row, strict=True)) for row in rows]

    def last_seq(self) -> int:
        with self._connect() as connection:
            last = connection.execute(f"SELECT MAX(seq) FROM {self.table}").fetchone()  # noqa: S608
        return int(last[0] or 0)

    def head(self) -> str:
        with self._connect() as connection:
            last = connection.execute(f"SELECT hash FROM {self.table} ORDER BY seq DESC LIMIT 1").fetchone()  # noqa: S608
        return last[0] if last else GENESIS

    def verify(self) -> ChainReport:
        """Recompute the whole chain. ``ok`` is false if any row was altered or removed."""
        cols = "".join(f", {c}" for c in self.columns)
        prev, expected_seq, count = GENESIS, 1, 0
        with self._connect() as connection:
            cursor = connection.execute(
                f"SELECT seq, ts{cols}, payload, prev_hash, hash FROM {self.table} ORDER BY seq"  # noqa: S608
            )
            for record in cursor:
                seq, ts, *middle = record
                values, body, prev_hash, digest = middle[:-3], middle[-3], middle[-2], middle[-1]
                if seq != expected_seq or prev_hash != prev or _row_hash(prev, seq, ts, values, body) != digest:
                    return ChainReport(False, count, prev, first_bad_seq=seq)
                prev, expected_seq, count = digest, seq + 1, count + 1
        return ChainReport(True, count, prev)

    def require_intact(self) -> None:
        report = self.verify()
        if not report.ok:
            raise ChainBroken(f"{self.table} hash chain is broken at seq {report.first_bad_seq}")
