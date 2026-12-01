"""The task-pack interface: everything a use case supplies to the generic runtime and loop.

A second use case implements :class:`TaskPack` and :class:`VerifierClient`; nothing in
``harness-core``, ``controlplane`` or ``evolve`` needs to change (goal 2).
"""

import threading
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict


class Case(BaseModel):
    """One task instance as the agent may see it. Never carries labels."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    split: str
    payload: dict[str, Any]


class Verdict(BaseModel):
    """Machine-readable verifier result for one case (FR-9, FR-11)."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    passed: bool
    reason: str
    detail: str = ""
    force_match: bool = False
    invariants: tuple[str, ...] = ()


class SubmissionSink:
    """Collects the single accepted submission and the names of tools called so far."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._submission: dict[str, Any] | None = None
        self._tools_called: list[str] = []

    def note_tool_call(self, name: str) -> None:
        with self._lock:
            self._tools_called.append(name)

    @property
    def tools_called(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._tools_called)

    def accept(self, submission: dict[str, Any]) -> bool:
        """Record the submission; returns ``False`` if one was already accepted."""
        with self._lock:
            if self._submission is not None:
                return False
            self._submission = submission
            return True

    @property
    def submission(self) -> dict[str, Any] | None:
        with self._lock:
            return self._submission


@runtime_checkable
class VerifierClient(Protocol):
    """Handle on the verifier, which runs in its own process with its own storage."""

    def verify(self, case_id: str, submission: dict[str, Any] | None, stop_reason: str) -> Verdict: ...

    def run_invariants(self, submissions: dict[str, dict[str, Any] | None]) -> list[str]: ...

    def close(self) -> None: ...


@runtime_checkable
class TaskPack(Protocol):
    name: str
    submit_tool_name: str

    def system_prompt(self) -> str: ...

    def case_prompt(self, case: Case) -> str: ...

    def build_tools(self, case: Case, sink: SubmissionSink) -> Sequence[BaseTool]: ...

    def split_names(self) -> Sequence[str]: ...

    def cases(self, split: str) -> Sequence[Case]: ...

    def get_case(self, case_id: str) -> Case: ...

    def open_verifier(self) -> VerifierClient: ...

    def dataset_manifest(self) -> dict[str, Any]:
        """Dataset seed, version and per-split hashes, recorded with every run (NFR-11)."""
        ...

    def blocked_literals(self, split: str) -> frozenset[str]:
        """Literals from a split that a patch must not mention (FR-20)."""
        ...
