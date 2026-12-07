"""Append-only trace store (F9, FR-14): every rollout's trajectory, tokens and verdict."""

import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from controlplane.chain import ChainedTable, ChainReport, Row


class RolloutRecord(BaseModel):
    """One episode of one case under one harness version."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    purpose: str
    harness_version: str
    case_id: str
    split: str
    seed: int
    model: str
    dataset_hash: str
    prompt_addendum: str = ""
    submission: dict[str, Any] | None = None
    stop_reason: str
    turns: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    passed: bool
    reason: str
    detail: str = ""
    force_match: bool = False
    invariants: tuple[str, ...] = ()
    events: list[dict[str, Any]] = Field(default_factory=list)
    hook_errors: list[dict[str, Any]] = Field(default_factory=list)
    executed_lines: dict[str, list[int]] = Field(default_factory=dict)
    flags: dict[str, bool] = Field(default_factory=dict)
    infra_retries: int = 0
    seq: int | None = None
    ts: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_key(self) -> str:
        return cache_key(self.harness_version, self.case_id, self.seed, self.model, self.dataset_hash, self.prompt_addendum)


def cache_key(version: str, case_id: str, seed: int, model: str, dataset_hash: str, addendum: str = "") -> str:
    material = "\x00".join((version, case_id, str(seed), model, dataset_hash, addendum))
    return hashlib.sha256(material.encode()).hexdigest()[:32]


_COLUMNS = ("run_id", "harness_version", "case_id", "split", "seed", "model", "passed", "cache_key")


class TraceStore:
    def __init__(self, path: Path) -> None:
        self._table = ChainedTable(path, "rollouts", _COLUMNS)

    def record(self, rollout: RolloutRecord) -> RolloutRecord:
        payload = rollout.model_dump(mode="json", exclude={"seq", "ts"})
        row = self._table.append(
            {
                "run_id": rollout.run_id,
                "harness_version": rollout.harness_version,
                "case_id": rollout.case_id,
                "split": rollout.split,
                "seed": rollout.seed,
                "model": rollout.model,
                "passed": int(rollout.passed),
                "cache_key": rollout.cache_key,
            },
            payload,
        )
        return rollout.model_copy(update={"seq": row.seq, "ts": row.ts})

    @staticmethod
    def _to_record(row: Row) -> RolloutRecord:
        return RolloutRecord.model_validate({**row.payload, "seq": row.seq, "ts": row.ts})

    def query(self, *, newest_first: bool = False, limit: int | None = None, **where: Any) -> list[RolloutRecord]:
        clean = {key: value for key, value in where.items() if value is not None}
        return [self._to_record(row) for row in self._table.query(clean, newest_first=newest_first, limit=limit)]

    def get(self, seq: int) -> RolloutRecord | None:
        rows = self._table.query({"seq": seq})
        return self._to_record(rows[0]) if rows else None

    def cached(self, key: str) -> RolloutRecord | None:
        """Most recent rollout with this cache key, if any (rollout caching)."""
        rows = self._table.query({"cache_key": key}, newest_first=True, limit=1)
        return self._to_record(rows[0]) if rows else None

    def summaries(self, *, after_seq: int = 0, run_id: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Scores and costs of rollouts after ``after_seq``, without their trajectories."""
        where = {"run_id": run_id} if run_id else None
        fields = ("purpose", "reason", "stop_reason", "turns", "input_tokens", "output_tokens", "latency_s")
        return self._table.project(fields, where, after_seq=after_seq, limit=limit)

    def last_seq(self) -> int:
        return self._table.last_seq()

    def verify(self) -> ChainReport:
        return self._table.verify()

    def head(self) -> str:
        return self._table.head()

    def export_parquet(self, path: Path) -> int:
        """Write a flat Parquet export (one row per rollout, trajectory as JSON text)."""
        import json

        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = self._table.query()
        scalar = (
            "run_id", "purpose", "harness_version", "case_id", "split", "seed", "model", "dataset_hash",
            "stop_reason", "turns", "input_tokens", "output_tokens", "latency_s", "passed", "reason",
            "detail", "force_match", "infra_retries",
        )  # fmt: skip
        columns: dict[str, list[Any]] = {"seq": [], "ts": [], "hash": [], **{name: [] for name in scalar}}
        for extra in ("submission", "events", "hook_errors", "executed_lines", "flags"):
            columns[extra] = []
        for row in rows:
            columns["seq"].append(row.seq)
            columns["ts"].append(row.ts)
            columns["hash"].append(row.hash)
            for name in scalar:
                columns[name].append(row.payload.get(name))
            for extra in ("submission", "events", "hook_errors", "executed_lines", "flags"):
                columns[extra].append(json.dumps(row.payload.get(extra), sort_keys=True))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), path)
        return len(rows)
