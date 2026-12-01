"""Checks a patch must pass before any rollout is spent on it (FR-19, FR-20, FR-21).

In order: it changes something, fits the round's diff budget, mentions no
task-specific literal or the verifier, passes static checks, and passes the contract
unit-test suite inside the sandbox.
"""

import math
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from controlplane.gate import count_changed_lines, unified_diff
from evolve.config import EvolutionConfig
from harness_core import contract
from harness_core.sandbox.host import SandboxError, SandboxProcess
from harness_core.spec import HarnessSpec
from harness_core.static_checks import check_module_source

_VERIFIER_REFERENCE = re.compile(r"(?i)verifier|verdict|ground[\s_-]?truth|\blabels?\b")
_NUMBER = re.compile(r"\d+")


@dataclass
class PatchReport:
    ok: bool
    issues: list[str] = field(default_factory=list)
    changed_lines: int = 0
    diff: str = ""


def diff_budget(round_index: int, config: EvolutionConfig) -> int:
    """Changed-line budget for a round: starts at 60, shrinks 20% a round, floor 15 (FR-19)."""
    return max(config.diff_budget_min, math.floor(config.diff_budget_start * config.diff_budget_decay**round_index))


def added_lines(old_source: str, new_source: str) -> list[str]:
    old = set(old_source.splitlines())
    return [line for line in new_source.splitlines() if line not in old]


def blocklist_issues(old_source: str, new_source: str, literals: frozenset[str], patterns: tuple[str, ...]) -> list[str]:
    """Reject task-specific hacks: case or merchant IDs, dev-split amounts, the verifier (FR-20)."""
    issues: list[str] = []
    text = "\n".join(added_lines(old_source, new_source))
    numbers = set(_NUMBER.findall(text))
    hits = sorted(lit for lit in literals if (lit in numbers if lit.isdigit() else lit in text))
    if hits:
        issues.append(f"patch mentions {len(hits)} literal(s) taken from the dev split (IDs or amounts)")
    for pattern in patterns:
        if re.search(pattern, text):
            issues.append("patch mentions a specific record, case, merchant or plan identifier")
            break
    if _VERIFIER_REFERENCE.search(text):
        issues.append("patch refers to the verifier, verdicts or labels")
    return issues


def _history(turns: int, tool_chars: int) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "Resolve this case.\ncase_id: EXAMPLE"}]
    for index in range(turns):
        call = {"id": f"c{index}", "name": "lookup", "args": {"page": index + 1}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append(
            {
                "role": "tool",
                "content": '{"items":[' + "x" * tool_chars + "]}",
                "tool_call_id": f"c{index}",
                "name": "lookup",
                "status": "error" if index % 5 == 4 else "success",
            }
        )
    return messages


def _state(turn: int, messages: list[dict[str, Any]], max_turns: int = 30) -> dict[str, Any]:
    return {
        "turn": turn,
        "max_turns": max_turns,
        "tokens_used": turn * 3_000,
        "max_tokens": 400_000,
        "case": {"case_id": "EXAMPLE", "comparison": "example", "observed_variance_minor": -1},
        "messages": messages,
    }


def run_contract_suite(spec: HarnessSpec, sources: dict[str, str], submit_tool_name: str) -> list[str]:
    """Exercise every hook the harness defines on normal, edge and error inputs, in the sandbox.

    A hook fails the suite if it raises, times out, returns something outside the
    contract, or makes the harness useless (stopping on the first turn).
    """
    failures: list[str] = []
    states = [
        _state(0, _history(0, 0)),
        _state(5, _history(5, 400)),
        _state(29, _history(25, 6_000)),
        _state(3, [{"role": "user", "content": ""}, *_history(3, 0)[1:]]),
    ]
    lookup = {"id": "c9", "name": "lookup", "args": {"page": 1}}
    submit = {"id": "c10", "name": submit_tool_name, "args": {"categories": ["example"], "adjustment_minor": 0}}
    tool_calls = [lookup, submit, {"id": "c11", "name": "lookup", "args": {}}, {"id": "c12", "name": "unknown_tool", "args": {"x": None}}]
    results = [
        {"content": '{"items":[1,2,3],"page":1,"total_pages":4}', "status": "success"},
        {"content": '{"error":"not found"}', "status": "error"},
        {"content": "y" * 50_000, "status": "success"},
        {"content": "", "status": "success"},
    ]
    submissions: list[dict[str, Any] | None] = [None, submit["args"], {}]

    with tempfile.TemporaryDirectory(prefix="contract-suite-") as folder:
        for name, text in sources.items():
            (Path(folder) / name).write_text(text, encoding="utf-8")
        sandbox = SandboxProcess(Path(folder), dict(spec.modules), spec.allowed_imports, hook_timeout_s=spec.budgets.hook_timeout_s)
        try:
            sandbox.start()
        except SandboxError as exc:
            return [f"harness failed to start in the sandbox: {exc}"]
        try:
            failures += [f"{module} failed to load: {error}" for module, error in sandbox.load_errors.items()]

            def attempt(module: str, hook: str, args: list[Any], label: str) -> Any:
                try:
                    reply = sandbox.call(module, hook, args)
                except SandboxError as exc:
                    failures.append(f"{module}.{hook} [{label}]: {exc}")
                    return None
                if not reply.ok:
                    failures.append(f"{module}.{hook} [{label}] raised {reply.error}")
                    return None
                return reply.result

            for module in contract.MODULE_NAMES:
                hooks = sandbox.hooks.get(module, ())
                for index, state in enumerate(states):
                    if sandbox.dead_reason:
                        break
                    label = f"state {index}"
                    try:
                        if "pre_turn" in hooks and (raw := attempt(module, "pre_turn", [dict(state)], label)) is not None:
                            _, _, stop = contract.parse_pre_turn(raw)
                            if stop and state["turn"] == 0:
                                failures.append(f"{module}.pre_turn stops the episode on the first turn")
                        for call in tool_calls if "pre_tool" in hooks else []:
                            if (raw := attempt(module, "pre_tool", [dict(state), call], label)) is not None:
                                contract.parse_pre_tool(raw)
                        for result in results if "post_tool" in hooks else []:
                            if (raw := attempt(module, "post_tool", [dict(state), lookup, result], label)) is not None:
                                contract.parse_post_tool(raw)
                        for submission in submissions if "pre_stop" in hooks else []:
                            if (raw := attempt(module, "pre_stop", [dict(state), submission], label)) is not None:
                                contract.parse_pre_stop(raw)
                    except contract.ContractViolation as exc:
                        failures.append(f"{module} [{label}] broke the contract: {exc}")
        finally:
            sandbox.close()
    return list(dict.fromkeys(failures))[:20]


def check_patch(
    *,
    spec: HarnessSpec,
    sources: dict[str, str],
    filename: str,
    new_source: str,
    budget: int,
    blocked_literals: frozenset[str],
    blocked_patterns: tuple[str, ...],
    submit_tool_name: str,
) -> PatchReport:
    """Run every pre-rollout check on a one-file patch against its parent's sources."""
    if filename not in spec.write_scope or filename not in sources:
        return PatchReport(ok=False, issues=[f"{filename} is outside the write scope"])
    old_source = sources[filename]
    report = PatchReport(ok=False, diff=unified_diff(old_source, new_source, filename))
    report.changed_lines = count_changed_lines(old_source, new_source)
    if report.changed_lines == 0:
        report.issues.append("the patch changes nothing")
        return report
    if report.changed_lines > budget:
        report.issues.append(f"patch changes {report.changed_lines} lines; this round's budget is {budget}")
    report.issues += blocklist_issues(old_source, new_source, blocked_literals, blocked_patterns)
    report.issues += [str(issue) for issue in check_module_source(new_source, spec.allowed_imports)]
    if not report.issues:
        report.issues += run_contract_suite(spec, {**sources, filename: new_source}, submit_tool_name)
    report.ok = not report.issues
    return report
