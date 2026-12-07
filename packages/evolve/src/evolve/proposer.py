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
from evolve.trace_tools import TraceExplorer
from harness_core import contract
from harness_core.contract import MODULE_NAMES
from harness_core.middleware import message_text, usage_tokens
from harness_core.store import LoadedHarness
from harness_core.telemetry import ATTR_MODULE, agent_span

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

Prefer deterministic code over messages to the model: a turn counter, a compaction \
rule, a stop check or an output filter fixes a class of failure reliably, while text \
telling the model to behave differently does not. Keep token cost per case at or below \
the parent's: the promotion gate rejects a harness that costs more per case than the \
seed harness did. You can read full dev trajectories with `list_runs`, `read_run` and \
`search_runs`, and earlier accepted patches with `harness_history`, when those tools \
are offered.

Work in this order: read CONTRACT.md and the target module, write the new module \
text, call `run_checks`, fix anything it reports, then reply with a two-sentence \
summary of the change and why it addresses the diagnosis.
"""

REWRITE_PROMPT = """\
You improve the harness of an AI agent by rewriting its code modules. You cannot change \
the model, the task prompt, the tools, the budgets or the scoring. You may rewrite any \
or all of the four modules, in one go, with no limit on the size of the change.

Follow the hook contract in CONTRACT.md exactly and import only allow-listed modules. \
Write each new module with `write_file`, call `run_checks`, fix anything it reports, \
then reply with a short summary of what you changed.
"""


def read_harness_file(harness: LoadedHarness, files: dict[str, str], name: str) -> str:
    """A module file from a private workspace copy, or the contract. Nothing else is reachable."""
    if name == CONTRACT_DOC:
        allowed = ", ".join(harness.spec.allowed_imports)
        return f"{contract.__doc__}\nAllowed imports: {allowed}\nState['memory'] is capped at 64,000 characters."
    if name not in files:
        return json.dumps({"error": f"unknown file; readable files are {[*sorted(files), CONTRACT_DOC]}"})
    return files[name]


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
        return read_harness_file(self.harness, self.files, name)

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
    cluster: Cluster,
    evidence: list[dict[str, Any]],
    module: str,
    filename: str,
    budget: int,
    prior_attempts: list[dict[str, Any]],
    lineage: list[dict[str, Any]] | None = None,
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
        f"share_of_failures: {cluster.share:.2f} ({cluster.count} rollouts over {cluster.n_cases} cases; "
        f"{cluster.solved_elsewhere} of those cases pass on another try)\n"
        f"diagnosis: {cluster.rationale}\n\n"
        f"Example trajectories:\n{json.dumps(evidence, indent=1)}"
        f"{earlier}" + (f"\n\nAccepted patches so far in this lineage:\n{json.dumps(lineage, indent=1)}" if lineage else "")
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
    explorer: TraceExplorer | None = None,
    lineage: list[dict[str, Any]] | None = None,
) -> Proposal:
    """Ask the optimizer model for a one-module patch; re-prompt with check failures up to ``max_attempts``."""
    module = cluster.suspect_module
    if module not in MODULE_NAMES:
        raise ValueError("cluster has no suspect module")
    filename = harness.spec.modules[module]
    workspace = Workspace(harness, filename, budget, blocked_literals, blocked_patterns, submit_tool_name)
    agent = create_agent(
        handle.model,
        [*workspace.tools(), *(explorer.tools() if explorer is not None else [])],
        system_prompt=PROPOSER_PROMPT,
        middleware=_limited(max_model_calls, handle),
    )
    messages: list[Any] = [HumanMessage(content=_brief(cluster, evidence, module, filename, budget, prior_attempts or [], lineage))]
    report = PatchReport(ok=False, issues=["the proposer made no edit"])
    summary = ""
    attempts = tokens = 0
    for attempts in range(1, max_attempts + 1):  # noqa: B007 - reported after the loop
        sent = len(messages)
        with agent_span("proposer", provider=handle.provider, request_model=handle.model_id, agent_version=harness.version_id,
                        attributes={ATTR_MODULE: module}):  # fmt: skip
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


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="One of the four module file names.")
    content: str = Field(description="The complete new text of that module file.", max_length=MAX_WRITE_CHARS)


@dataclass
class RewriteWorkspace:
    """Workspace for the ungated full-rewrite baseline: every module in write scope, at once.

    Only the checks needed to load and run the code remain (static checks and the
    contract suite). There is no diff budget, no blocklist and no promotion gate, as in
    the paper's "Unconstrained Full-Harness Rewrite".
    """

    harness: LoadedHarness
    submit_tool_name: str
    files: dict[str, str] = field(init=False)
    writes: int = 0

    def __post_init__(self) -> None:
        self.files = dict(self.harness.sources)

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(self.harness.spec.modules[m] for m in MODULE_NAMES)

    def changed(self) -> dict[str, str]:
        return {name: self.files[name] for name in self.targets if self.files[name] != self.harness.sources[name]}

    def read(self, name: str) -> str:
        return read_harness_file(self.harness, self.files, name)

    @property
    def readable(self) -> tuple[str, ...]:
        return (*sorted(self.files), CONTRACT_DOC)

    def write(self, name: str, content: str) -> str:
        if name not in self.targets or name not in self.harness.spec.write_scope:
            return json.dumps({"error": f"only these files can be written: {list(self.targets)}"})
        self.files[name] = content if content.endswith("\n") else content + "\n"
        self.writes += 1
        return json.dumps({"written": name, "chars": len(content)})

    def check(self) -> PatchReport:
        changed = self.changed()
        if not changed:
            return PatchReport(ok=False, issues=["the rewrite changes nothing"])
        sources = dict(self.harness.sources)
        report = PatchReport(ok=True)
        diffs: list[str] = []
        for name, new_source in changed.items():
            one = check_patch(
                spec=self.harness.spec, sources=sources, filename=name, new_source=new_source, budget=10**9,
                blocked_literals=frozenset(), blocked_patterns=(), submit_tool_name=self.submit_tool_name,
            )  # fmt: skip
            sources[name] = new_source
            report.changed_lines += one.changed_lines
            report.issues += [f"{name}: {issue}" for issue in one.issues]
            diffs.append(one.diff)
        report.ok = not report.issues
        report.diff = "\n".join(diffs)
        return report

    def tools(self) -> list[BaseTool]:
        def read_file(name: str) -> str:
            return self.read(name)

        def write_file(name: str, content: str) -> str:
            return self.write(name, content)

        def run_checks() -> str:
            report = self.check()
            return json.dumps({"ok": report.ok, "changed_lines": report.changed_lines, "issues": report.issues})

        return [
            StructuredTool.from_function(func=read_file, name="read_file", args_schema=ReadArgs,
                                         description=f"Read a harness file. Files: {', '.join(self.readable)}."),
            StructuredTool.from_function(func=write_file, name="write_file", args_schema=WriteFileArgs,
                                         description=f"Replace the full text of one module file: {', '.join(self.targets)}."),
            StructuredTool.from_function(func=run_checks, name="run_checks", args_schema=NoArgs,
                                         description="Run the static and contract checks on every changed module."),
        ]  # fmt: skip


@dataclass
class Rewrite:
    ok: bool
    sources: dict[str, str]
    report: PatchReport
    summary: str
    tokens: int


def rewrite_harness(
    *,
    harness: LoadedHarness,
    clusters: list[Cluster],
    evidence: dict[str, Any],
    submit_tool_name: str,
    handle: ModelHandle,
    max_model_calls: int,
    explorer: TraceExplorer | None = None,
) -> Rewrite:
    """One optimizer session that may rewrite all four modules at once (the ungated baseline)."""
    workspace = RewriteWorkspace(harness, submit_tool_name)
    agent = create_agent(
        handle.model,
        [*workspace.tools(), *(explorer.tools() if explorer is not None else [])],
        system_prompt=REWRITE_PROMPT,
        middleware=_limited(max_model_calls, handle),
    )
    brief = (
        f"target_files: {', '.join(workspace.targets)}\n\n"
        f"Failure clusters on the dev split:\n{json.dumps([c.model_dump(mode='json', exclude={'member_case_ids'}) for c in clusters], indent=1)}\n\n"
        f"Example trajectories by cluster:\n{json.dumps(evidence, indent=1)}"
    )
    messages: list[Any] = [HumanMessage(content=brief)]
    with agent_span("rewriter", provider=handle.provider, request_model=handle.model_id, agent_version=harness.version_id):
        state = agent.invoke({"messages": messages}, config={"recursion_limit": 6 * max_model_calls + 20})
    out = list(state["messages"])
    tokens = usage_tokens(out[1:])
    summary = message_text(out[-1].content)[:1000] if out else ""
    report = workspace.check() if workspace.writes else PatchReport(ok=False, issues=["the optimizer made no edit"])
    return Rewrite(report.ok, dict(workspace.files), report, summary, tokens)
