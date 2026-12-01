"""Harness registry (F8, FR-13) and audit log (NFR-14), as one append-only event stream.

Nothing is ever updated. A version's status, scores, approver and the current default
are all derived by replaying events, so the full history of every decision (who or
what decided, when, on which evidence) is the data itself.
"""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from controlplane.chain import ChainedTable, ChainReport, Row

Status = Literal["candidate", "rejected", "promoted", "rolled_back"]


class RegistryError(RuntimeError):
    """The requested registry transition is not allowed."""


class VersionView(BaseModel):
    """Everything the registry knows about one harness version (FR-13)."""

    model_config = ConfigDict(frozen=True)

    version_id: str
    parent_id: str | None
    module: str | None
    diff: str
    diagnosis: dict[str, Any] | None
    status: Status
    approver: str | None
    created_by: str
    created_at: str
    run_id: str | None
    is_default: bool = False
    scores: dict[str, dict[str, Any]] = Field(default_factory=dict)
    gate: dict[str, Any] | None = None
    history: tuple[dict[str, Any], ...] = ()


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    version_id: str
    requested_at: str
    evidence: dict[str, Any]
    decision: Literal["approve", "reject"] | None = None
    approver: str | None = None
    decided_at: str | None = None
    comment: str = ""


def score_key(split: str, model: str) -> str:
    return f"{split}@{model}"


class Registry:
    def __init__(self, path: Path) -> None:
        self._events = ChainedTable(path, "registry_events", ("kind", "version_id", "run_id", "actor"))

    def _emit(self, kind: str, actor: str, payload: dict[str, Any], version_id: str | None = None, run_id: str | None = None) -> Row:
        if not actor.strip():
            raise RegistryError("every registry event needs an actor")
        return self._events.append({"kind": kind, "version_id": version_id, "run_id": run_id, "actor": actor}, payload)

    # ---- writes -------------------------------------------------------------------

    def register_version(
        self,
        version_id: str,
        *,
        parent_id: str | None,
        module: str | None,
        diff: str,
        diagnosis: dict[str, Any] | None,
        actor: str,
        run_id: str | None = None,
    ) -> VersionView:
        """Record a new version as a candidate. Idempotent for an already known ID."""
        existing = self.get_version(version_id)
        if existing is not None:
            return existing
        if parent_id is not None and self.get_version(parent_id) is None:
            raise RegistryError(f"parent {parent_id} is not registered")
        self._emit(
            "version_registered",
            actor,
            {"parent_id": parent_id, "module": module, "diff": diff, "diagnosis": diagnosis},
            version_id,
            run_id,
        )
        view = self.get_version(version_id)
        assert view is not None
        return view

    def record_scores(self, version_id: str, split: str, model: str, stats: dict[str, Any], actor: str, run_id: str | None = None) -> None:
        self._require(version_id)
        self._emit("scores_recorded", actor, {"split": split, "model": model, "stats": stats}, version_id, run_id)

    def record_gate(self, version_id: str, decision: dict[str, Any], actor: str, run_id: str | None = None) -> None:
        self._require(version_id)
        self._emit("gate_evaluated", actor, decision, version_id, run_id)

    def reject(self, version_id: str, actor: str, reason: str, evidence: dict[str, Any] | None = None, run_id: str | None = None) -> None:
        view = self._require(version_id)
        if view.status != "candidate":
            raise RegistryError(f"only a candidate can be rejected; {version_id} is {view.status}")
        self._emit("rejected", actor, {"reason": reason, "evidence": evidence or {}}, version_id, run_id)

    def promote(self, version_id: str, approver: str, evidence: dict[str, Any], run_id: str | None = None) -> None:
        """Make a candidate the default. ``approver`` is the human (or bootstrap) who decided."""
        view = self._require(version_id)
        if view.status == "promoted" and view.is_default:
            return
        if view.status not in ("candidate",):
            raise RegistryError(f"only a candidate can be promoted; {version_id} is {view.status}")
        previous = self.default_version()
        self._emit("promoted", approver, {"evidence": evidence, "previous_default": previous}, version_id, run_id)

    def rollback(self, to_version_id: str, actor: str, reason: str) -> None:
        """Point the default back at an earlier promoted version (FR-31)."""
        target = self._require(to_version_id)
        current = self.default_version()
        if to_version_id == current:
            raise RegistryError(f"{to_version_id} is already the default")
        if not any(event["kind"] == "promoted" for event in target.history):
            raise RegistryError(f"{to_version_id} was never promoted; cannot roll back to it")
        self._emit("rolled_back", actor, {"reason": reason, "from": current, "to": to_version_id}, to_version_id)

    def request_approval(self, run_id: str, version_id: str, evidence: dict[str, Any], actor: str) -> None:
        self._require(version_id)
        if self.approval(run_id, version_id) is None:
            self._emit("approval_requested", actor, {"evidence": evidence}, version_id, run_id)

    def decide_approval(
        self, run_id: str, version_id: str, decision: Literal["approve", "reject"], approver: str, comment: str = ""
    ) -> Approval:
        approval = self.approval(run_id, version_id)
        if approval is None:
            raise RegistryError("no approval was requested for this run and version")
        if approval.decision is not None:
            raise RegistryError(f"already decided: {approval.decision} by {approval.approver}")
        if decision not in ("approve", "reject"):
            raise RegistryError("decision must be approve or reject")
        self._emit("approval_decided", approver, {"decision": decision, "comment": comment}, version_id, run_id)
        decided = self.approval(run_id, version_id)
        assert decided is not None
        return decided

    def log_run_event(self, run_id: str, stage: str, payload: dict[str, Any], actor: str = "orchestrator") -> None:
        self._emit("run_event", actor, {"stage": stage, **payload}, None, run_id)

    # ---- reads --------------------------------------------------------------------

    def _require(self, version_id: str) -> VersionView:
        view = self.get_version(version_id)
        if view is None:
            raise RegistryError(f"unknown version {version_id}")
        return view

    def _build_views(self) -> dict[str, VersionView]:
        raw: dict[str, dict[str, Any]] = {}
        default: str | None = None
        for row in self._events.query():
            kind, version_id, payload = row.values["kind"], row.values["version_id"], row.payload
            if kind == "run_event" or version_id is None:
                continue
            entry = {"seq": row.seq, "ts": row.ts, "kind": kind, "actor": row.values["actor"], "run_id": row.values["run_id"]}
            if kind == "version_registered":
                raw[version_id] = {
                    "version_id": version_id, "parent_id": payload["parent_id"], "module": payload["module"],
                    "diff": payload["diff"], "diagnosis": payload["diagnosis"], "status": "candidate",
                    "approver": None, "created_by": row.values["actor"], "created_at": row.ts,
                    "run_id": row.values["run_id"], "scores": {}, "gate": None, "history": [entry],
                }  # fmt: skip
                continue
            view = raw.get(version_id)
            if view is None:
                continue
            if kind == "scores_recorded":
                view["scores"][score_key(payload["split"], payload["model"])] = payload["stats"]
            elif kind == "gate_evaluated":
                view["gate"] = payload
            elif kind == "rejected":
                view["status"] = "rejected"
                entry["reason"] = payload["reason"]
            elif kind == "promoted":
                view["status"], view["approver"], default = "promoted", row.values["actor"], version_id
            elif kind == "rolled_back":
                if payload["from"] in raw:
                    raw[payload["from"]]["status"] = "rolled_back"
                view["status"], default = "promoted", version_id
                entry["reason"] = payload["reason"]
            elif kind == "approval_decided":
                entry["decision"] = payload["decision"]
            view["history"].append(entry)
        views = {}
        for version_id, view in raw.items():
            view["history"] = tuple(view["history"])
            views[version_id] = VersionView(**view, is_default=version_id == default)
        return views

    def versions(self) -> list[VersionView]:
        return sorted(self._build_views().values(), key=lambda v: v.created_at)

    def get_version(self, version_id: str) -> VersionView | None:
        return self._build_views().get(version_id)

    def default_version(self) -> str | None:
        return next((v.version_id for v in self._build_views().values() if v.is_default), None)

    def lineage(self, version_id: str) -> list[VersionView]:
        """The version and all its ancestors, oldest first."""
        views = self._build_views()
        chain: list[VersionView] = []
        current: str | None = version_id
        while current is not None and current in views:
            chain.append(views[current])
            current = views[current].parent_id
        return list(reversed(chain))

    def _approvals(self) -> dict[tuple[str, str], Approval]:
        approvals: dict[tuple[str, str], Approval] = {}
        for row in self._events.query():
            kind = row.values["kind"]
            key = (row.values["run_id"], row.values["version_id"])
            if kind == "approval_requested":
                approvals[key] = Approval(run_id=key[0], version_id=key[1], requested_at=row.ts, evidence=row.payload["evidence"])
            elif kind == "approval_decided" and key in approvals:
                approvals[key] = approvals[key].model_copy(
                    update={
                        "decision": row.payload["decision"],
                        "approver": row.values["actor"],
                        "decided_at": row.ts,
                        "comment": row.payload.get("comment", ""),
                    }
                )
        return approvals

    def approval(self, run_id: str, version_id: str) -> Approval | None:
        return self._approvals().get((run_id, version_id))

    def pending_approvals(self) -> list[Approval]:
        return [a for a in self._approvals().values() if a.decision is None]

    def run_events(self, run_id: str) -> list[dict[str, Any]]:
        return [
            {"seq": row.seq, "ts": row.ts, **row.payload}
            for row in self._events.query({"run_id": run_id})
            if row.values["kind"] == "run_event"
        ]

    def run_ids(self) -> list[str]:
        seen: dict[str, None] = {}
        for row in self._events.query({"kind": "run_event"}):
            seen.setdefault(row.values["run_id"], None)
        return list(seen)

    def audit_log(self) -> list[dict[str, Any]]:
        """Every decision event in order: who or what decided, when and on which evidence."""
        return [
            {"seq": row.seq, "ts": row.ts, "hash": row.hash, **row.values, "payload": row.payload}
            for row in self._events.query()
            if row.values["kind"] != "run_event"
        ]

    def export(self) -> dict[str, Any]:
        """Governance export: every version with lineage, plus the audit log and chain proof."""
        report = self.verify()
        return {
            "chain": {"ok": report.ok, "rows": report.rows, "head": report.head},
            "default_version": self.default_version(),
            "versions": [view.model_dump(mode="json") for view in self.versions()],
            "audit_log": self.audit_log(),
        }

    def verify(self) -> ChainReport:
        return self._events.verify()

    def head(self) -> str:
        return self._events.head()
