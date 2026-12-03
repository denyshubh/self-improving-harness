"""Proposer (F11, FR-18): an agent that edits exactly one harness module per step.

Least privilege is enforced by the tools, not by instructions. The proposer works on
a private copy of the parent harness. It can read the four module files and the
contract, and it can replace the text of one file: the write tool takes no path at
all, so there is nothing to aim elsewhere. It has no tool that reaches the data
store, labels, verifier, trace store, registry or budgets.
"""

import json
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from evolve.diagnoser import Cluster
from evolve.models import ModelHandle
from evolve.models import limited_middleware as _limited
from evolve.patch_checks import PatchReport, check_patch
from harness_core import contract
from harness_core.contract import MODULE_NAMES
from harness_core.middleware import message_text, usage_tokens
from harness_core.store import LoadedHarness

CONTRACT_DOC = "CONTRACT.md"
MAX_WRITE_CHARS = 24_000

PROPOSER_PROMPT = """\
You improve the harness of an AI agent by editing one code module. You cannot change \
the model, the task prompt, the tools, the budgets or the scoring.

You are given a diagnosis of a failure cluster and one target module. Make the \
smallest change to that module that fixes the diagnosed harness fault for this whole \
class of failure.

Rules, all enforced by automated checks:
- Edit only the target module, with `write_module`. Read anything with `read_file`.
- Stay within the changed-line budget you are given.
- Write general logic. Never mention specific case, merchant or record IDs, specific \
amounts, or the scoring system.
- Follow the hook contract in CONTRACT.md exactly. Import only allow-listed modules.
- Hooks must be fast, deterministic and must not raise on odd input.

Work in this order: read CONTRACT.md and the target module, write the new module \
text, call `run_checks`, fix anything it reports, then reply with a two-sentence \
summary of the change and why it addresses the diagnosis.
"""


class ReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="One of the module file names, or CONTRACT.md.")


class WriteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(description="The complete new text of the target module file.", max_length=MAX_WRITE_CHARS)


class NoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class Workspace:
    """The proposer's private, in-memory copy of the parent harness."""

    harness: LoadedHarness
    target_file: str
    budget: int
    blocked_literals: frozenset[str]
    blocked_patterns: tuple[str, ...]
    submit_tool_name: str
    files: dict[str, str] = field(init=False)
    writes: int = 0

    def __post_init__(self) -> None:
        if self.target_file not in self.harness.spec.write_scope:
            raise ValueError(f"{self.target_file} is outside the harness write scope")
        self.files = dict(self.harness.sources)

    @property
    def readable(self) -> tuple[str, ...]:
        return (*sorted(self.files), CONTRACT_DOC)

    def read(self, name: str) -> str:
        if name == CONTRACT_DOC:
            allowed = ", ".join(self.harness.spec.allowed_imports)
            return f"{contract.__doc__}\nAllowed imports: {allowed}\nState['memory'] is capped at 64,000 characters."
        if name not in self.files:
            return json.dumps({"error": f"unknown file; readable files are {list(self.readable)}"})
        return self.files[name]

    def write(self, content: str) -> str:
        if len(content) > MAX_WRITE_CHARS:
            return json.dumps({"error": "content too large"})
        self.files[self.target_file] = content if content.endswith("\n") else content + "\n"
        self.writes += 1
        return json.dumps({"written": self.target_file, "chars": len(content)})

    def check(self) -> PatchReport:
        return check_patch(
            spec=self.harness.spec,
            sources=self.harness.sources,
            filename=self.target_file,
            new_source=self.files[self.target_file],
            budget=self.budget,
            blocked_literals=self.blocked_literals,
            blocked_patterns=self.blocked_patterns,
            submit_tool_name=self.submit_tool_name,
        )

    def tools(self) -> list[BaseTool]:
        def read_file(name: str) -> str:
            return self.read(name)

        def write_module(content: str) -> str:
            return self.write(content)

        def run_checks() -> str:
            report = self.check()
            return json.dumps({"ok": report.ok, "changed_lines": report.changed_lines, "budget": self.budget, "issues": report.issues})

        return [
            StructuredTool.from_function(
                func=read_file,
                name="read_file",
                description=f"Read a harness file. Files: {', '.join(self.readable)}.",
                args_schema=ReadArgs,
            ),
            StructuredTool.from_function(
                func=write_module,
                name="write_module",
                description=f"Replace the full text of the target module ({self.target_file}). No other file can be written.",
                args_schema=WriteArgs,
            ),
            StructuredTool.from_function(
                func=run_checks,
                name="run_checks",
                description="Run the diff budget, blocklist, static and contract checks on your current edit.",
                args_schema=NoArgs,
            ),
        ]


@dataclass
class Proposal:
    ok: bool
    module: str
    filename: str
    new_source: str
    report: PatchReport
    summary: str
    attempts: int
    tokens: int


def _brief(
    cluster: Cluster, evidence: list[dict[str, Any]], module: str, filename: str, budget: int, prior_attempts: list[dict[str, Any]]
) -> str:
    earlier = ""
    if prior_attempts:
        earlier = (
            "\n\nEarlier patches to this harness were rejected by the promotion gate. Do not repeat them; "
            "fix the diagnosed fault without causing the regression each one was rejected for:\n"
            f"{json.dumps(prior_attempts, indent=1)}"
        )
    return (
        f"target_module: {module}\n"
        f"target_file: {filename}\n"
        f"changed_line_budget: {budget}\n"
        f"failure_signature: {cluster.signature}\n"
        f"share_of_failures: {cluster.share:.2f} ({cluster.count} rollouts)\n"
        f"diagnosis: {cluster.rationale}\n\n"
        f"Example trajectories:\n{json.dumps(evidence, indent=1)}"
        f"{earlier}"
    )


def propose(
    *,
    harness: LoadedHarness,
    cluster: Cluster,
    evidence: list[dict[str, Any]],
    budget: int,
    blocked_literals: frozenset[str],
    blocked_patterns: tuple[str, ...],
    submit_tool_name: str,
    handle: ModelHandle,
    max_attempts: int,
    max_model_calls: int,
    prior_attempts: list[dict[str, Any]] | None = None,
) -> Proposal:
    """Ask the optimizer model for a one-module patch; re-prompt with check failures up to ``max_attempts``."""
    module = cluster.suspect_module
    if module not in MODULE_NAMES:
        raise ValueError("cluster has no suspect module")
    filename = harness.spec.modules[module]
    workspace = Workspace(harness, filename, budget, blocked_literals, blocked_patterns, submit_tool_name)
    agent = create_agent(
        handle.model,
        workspace.tools(),
        system_prompt=PROPOSER_PROMPT,
        middleware=_limited(max_model_calls, handle),
    )
    messages: list[Any] = [HumanMessage(content=_brief(cluster, evidence, module, filename, budget, prior_attempts or []))]
    report = PatchReport(ok=False, issues=["the proposer made no edit"])
    summary = ""
    attempts = tokens = 0
    for attempts in range(1, max_attempts + 1):  # noqa: B007 - reported after the loop
        sent = len(messages)
        state = agent.invoke({"messages": messages}, config={"recursion_limit": 6 * max_model_calls + 20})
        messages = list(state["messages"])
        tokens += usage_tokens(messages[sent:])
        last = messages[-1] if messages else None
        summary = message_text(last.content)[:1000] if last is not None else ""
        report = workspace.check() if workspace.writes else report
        if report.ok:
            break
        messages.append(
            HumanMessage(
                content="The automated checks rejected the edit:\n- "
                + "\n- ".join(report.issues)
                + "\nFix the module and run the checks again."
            )
        )
    return Proposal(report.ok, module, filename, workspace.files[filename], report, summary, attempts, tokens)
