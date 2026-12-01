"""The versioned harness spec: module files, budgets, write scope and import allow-list."""

import hashlib
import json
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harness_core.contract import CONTRACT_VERSION, MODULE_NAMES

SPEC_FILENAME = "harness.json"

DEFAULT_ALLOWED_IMPORTS = (
    "collections",
    "dataclasses",
    "decimal",
    "functools",
    "itertools",
    "json",
    "math",
    "re",
    "string",
    "typing",
)


class PrivilegeGrowthError(ValueError):
    """A child harness asked for more than its parent had (NFR-4)."""


class Budgets(BaseModel):
    """Per-case ceilings named by the spec. The runtime enforces them, never the modules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_turns: int = Field(ge=1, le=200)
    max_tokens_per_case: int = Field(ge=1_000)
    hook_timeout_s: float = Field(gt=0, le=30)


class HarnessSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    contract_version: int = CONTRACT_VERSION
    parent: str | None = None
    modules: dict[str, str]
    budgets: Budgets
    write_scope: tuple[str, ...]
    allowed_imports: tuple[str, ...] = DEFAULT_ALLOWED_IMPORTS

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.contract_version != CONTRACT_VERSION:
            raise ValueError(f"unsupported contract version {self.contract_version}")
        if tuple(sorted(self.modules)) != tuple(sorted(MODULE_NAMES)):
            raise ValueError(f"modules must be exactly {MODULE_NAMES}")
        files = list(self.modules.values())
        if len(set(files)) != len(files):
            raise ValueError("each module needs its own file")
        for name in files:
            if "/" in name or "\\" in name or not name.endswith(".py") or name.startswith("."):
                raise ValueError(f"module file {name!r} must be a plain .py file name")
        if not set(self.write_scope) <= set(files):
            raise ValueError("write_scope may only name module files")
        return self

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def module_for_file(self, filename: str) -> str:
        for module, name in self.modules.items():
            if name == filename:
                return module
        raise KeyError(filename)

    def child(self, parent_id: str) -> HarnessSpec:
        return self.model_copy(update={"parent": parent_id})


def content_hash(spec: HarnessSpec, sources: dict[str, str]) -> str:
    """Content address of a harness version: the spec plus every module file."""
    digest = hashlib.sha256()
    digest.update(spec.canonical_json().encode())
    for filename in sorted(spec.modules.values()):
        digest.update(b"\x00" + filename.encode() + b"\x00")
        digest.update(sources[filename].encode())
    return "h" + digest.hexdigest()[:16]


def assert_no_privilege_growth(child: HarnessSpec, parent: HarnessSpec) -> None:
    """Reject a child that widens budgets, imports, write scope or module layout."""
    problems: list[str] = []
    if child.modules != parent.modules:
        problems.append("module files changed")
    if child.budgets.max_turns > parent.budgets.max_turns:
        problems.append("max_turns raised")
    if child.budgets.max_tokens_per_case > parent.budgets.max_tokens_per_case:
        problems.append("max_tokens_per_case raised")
    if child.budgets.hook_timeout_s > parent.budgets.hook_timeout_s:
        problems.append("hook_timeout_s raised")
    if not set(child.allowed_imports) <= set(parent.allowed_imports):
        problems.append("import allow-list widened")
    if not set(child.write_scope) <= set(parent.write_scope):
        problems.append("write scope widened")
    if problems:
        raise PrivilegeGrowthError("; ".join(problems))
