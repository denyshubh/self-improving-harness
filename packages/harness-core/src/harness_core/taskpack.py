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


class SplitRoles(BaseModel):
    """Which of a pack's splits plays which role in the protocol.

    Only ``dev`` drives proposals, only ``dev`` and ``validation`` drive promotion, and
    the ``test`` splits are scored for final reports only. ``primary_test`` is the split
    payback and ablations are measured on.
    """

    model_config = ConfigDict(frozen=True)

    dev: str = "dev"
    validation: str = "validation"
    test: tuple[str, ...] = ("test_id", "test_ood")
    primary_test: str = "test_id"

    def check(self, available: Sequence[str]) -> list[str]:
        """Problems with these roles against the splits a pack actually has."""
        problems = [f"split '{name}' does not exist" for name in (self.dev, self.validation, *self.test) if name not in available]
        if self.primary_test not in self.test:
            problems.append(f"primary_test '{self.primary_test}' is not one of the test splits")
        if len({self.dev, self.validation, *self.test}) != 2 + len(self.test):
            problems.append("dev, validation and test splits must all be different")
        return problems


# Optional task-pack members. The generic loop looks them up with ``getattr`` so a pack
# only implements what it needs:
#
# * ``split_roles: SplitRoles``: split names, when they are not the defaults.
# * ``split_titles: dict[str, str]``: human titles for splits in reports.
# * ``failure_titles: dict[str, str]``: plain-language names for verdict reasons, for the live view.
# * ``seed_dir: Path``: the pack's own seed harness, instead of the generic one.
# * ``blocked_patterns: tuple[str, ...]``: regexes a patch must not match (FR-20).
# * ``process_flags(case, submission, events) -> dict[str, bool]``: per-episode process
#   checks (for example "submitted without checking its arithmetic"), reported as
#   rates next to accuracy.
# * ``guarded_flags: tuple[str, ...]``: the process flags whose rate a promoted harness
#   must not raise. They join the promotion gate as extra checks.


def split_roles(pack: object) -> SplitRoles:
    roles = getattr(pack, "split_roles", None)
    return roles if isinstance(roles, SplitRoles) else SplitRoles()


def split_title(pack: object, split: str) -> str:
    titles = getattr(pack, "split_titles", None) or {}
    return str(titles.get(split, split))


def process_flags(pack: object, case: Case, submission: dict[str, Any] | None, events: Sequence[dict[str, Any]]) -> dict[str, bool]:
    """The pack's process flags for one episode; empty when the pack defines none."""
    compute = getattr(pack, "process_flags", None)
    if compute is None:
        return {}
    return {str(name): bool(value) for name, value in compute(case, submission, events).items()}


def guarded_flags(pack: object) -> tuple[str, ...]:
    return tuple(getattr(pack, "guarded_flags", ()) or ())
