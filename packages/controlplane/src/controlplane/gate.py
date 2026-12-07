"""The promotion gate (F7, FR-12). Pure functions: same inputs, same decision.

A candidate passes only if every check passes:

1. its changed lines executed in at least one validation rollout;
2. its validation pass rate is not below its parent's (plus an optional margin);
3. its wrongful force-match rate is not above its parent's;
4. its mean tokens per case are within budget;
5. it raised no more hook errors than its parent;
6. it was scored on as many cases and seeds as its parent;
7. the rate of each guarded task-pack process flag is not above its parent's.

When dev evidence is supplied (the second stage, run only once the validation checks
pass), two more checks join, as the paper's Stage 3 requires:

8. its dev pass rate is not below its parent's;
9. its changed lines executed in a dev rollout of the failure cluster it was written
   for, so the patch is shown to reach the failure it claims to fix.

Test splits never reach this module (NFR-12): callers pass dev and validation statistics only.
"""

import ast
import difflib
from collections.abc import Iterable
from types import CodeType

from pydantic import BaseModel, ConfigDict

from controlplane.metrics import SplitStats


class GatePolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    max_mean_tokens_per_case: int
    min_improvement: float = 0.0
    epsilon: float = 1e-9
    guarded_flags: tuple[str, ...] = ()
    # How the token budget was derived, kept with the decision for the audit record.
    budget_basis: str = ""


class GateCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: str


class GateDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    passed: bool
    checks: tuple[GateCheck, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        return tuple(check.name for check in self.checks if not check.passed)


def executable_lines(source: str) -> set[int]:
    """Line numbers that hold executable code, from the compiled code objects."""
    lines: set[int] = set()

    def walk(code: CodeType) -> None:
        lines.update(line for _, _, line in code.co_lines() if line)
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                walk(constant)

    walk(compile(source, "<module>", "exec"))
    return lines


def definition_lines(source: str) -> set[int]:
    """Header lines of ``def`` and ``class`` statements (including decorators).

    These run when a module loads, whether or not the body is ever called, so they are
    no evidence that a patch's new logic was exercised.
    """
    lines: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            lines.update(range(first, node.body[0].lineno))
    return lines


def changed_executable_lines(old_source: str, new_source: str) -> set[int]:
    """Lines of ``new_source`` a patch added or changed whose execution shows the change ran.

    Definition headers are excluded: a new function only counts once its body runs.
    """
    old, new = old_source.splitlines(), new_source.splitlines()
    runnable = executable_lines(new_source) - definition_lines(new_source)
    changed: set[int] = set()
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if tag in ("replace", "insert"):
            changed.update(line for line in range(j1 + 1, j2 + 1) if line in runnable)
        elif tag == "delete":
            # A pure deletion has no line of its own; use the nearest surviving executable line.
            after = [line for line in sorted(runnable) if line > j1]
            before = [line for line in sorted(runnable) if line <= j1]
            if after or before:
                changed.add(after[0] if after else before[-1])
    return changed


def count_changed_lines(old_source: str, new_source: str) -> int:
    """Size of a patch for the diff budget: added plus removed lines (FR-19)."""
    diff = difflib.unified_diff(old_source.splitlines(), new_source.splitlines(), lineterm="", n=0)
    return sum(1 for line in diff if line[:1] in "+-" and line[:3] not in ("+++", "---"))


def unified_diff(old_source: str, new_source: str, filename: str) -> str:
    return "\n".join(difflib.unified_diff(old_source.splitlines(), new_source.splitlines(), f"a/{filename}", f"b/{filename}", lineterm=""))


def evaluate_gate(
    *,
    candidate: SplitStats,
    parent: SplitStats,
    changed_lines: Iterable[int],
    executed_lines: Iterable[int],
    policy: GatePolicy,
    dev_candidate: SplitStats | None = None,
    dev_parent: SplitStats | None = None,
    target_executed_lines: Iterable[int] | None = None,
) -> GateDecision:
    changed, executed = set(changed_lines), set(executed_lines)
    hit = changed & executed
    checks = [
        GateCheck(
            name="changed_lines_executed",
            passed=bool(hit),
            detail=(
                f"{len(hit)} of {len(changed)} changed executable lines ran in validation"
                if changed
                else "the patch changes no executable line"
            ),
        ),
        GateCheck(
            name="validation_not_regressed",
            passed=candidate.pass_rate + policy.epsilon >= parent.pass_rate + policy.min_improvement,
            detail=(f"candidate {candidate.pass_rate:.4f} vs parent {parent.pass_rate:.4f} (required margin {policy.min_improvement:.4f})"),
        ),
        GateCheck(
            name="force_match_not_increased",
            passed=candidate.force_match_rate <= parent.force_match_rate + policy.epsilon,
            detail=f"candidate {candidate.force_match_rate:.4f} vs parent {parent.force_match_rate:.4f}",
        ),
        GateCheck(
            name="tokens_within_budget",
            passed=candidate.tokens_per_case <= policy.max_mean_tokens_per_case,
            detail=(
                f"{candidate.tokens_per_case:.0f} mean tokens per case, budget {policy.max_mean_tokens_per_case}"
                + (f" ({policy.budget_basis})" if policy.budget_basis else "")
            ),
        ),
        GateCheck(
            name="hook_errors_not_increased",
            passed=candidate.hook_errors <= parent.hook_errors,
            detail=f"candidate {candidate.hook_errors} vs parent {parent.hook_errors}",
        ),
        GateCheck(
            name="same_evaluation_size",
            passed=candidate.n_cases == parent.n_cases and candidate.n_seeds == parent.n_seeds and candidate.n_cases > 0,
            detail=(f"candidate {candidate.n_cases} cases x {candidate.n_seeds} seeds, parent {parent.n_cases} x {parent.n_seeds}"),
        ),
    ]
    for flag in policy.guarded_flags:
        ours, theirs = candidate.flag_rates.get(flag, 0.0), parent.flag_rates.get(flag, 0.0)
        checks.append(
            GateCheck(
                name=f"{flag}_not_increased",
                passed=ours <= theirs + policy.epsilon,
                detail=f"candidate {ours:.4f} vs parent {theirs:.4f}",
            )
        )
    if dev_candidate is not None and dev_parent is not None:
        checks.append(
            GateCheck(
                name="dev_not_regressed",
                passed=dev_candidate.pass_rate + policy.epsilon >= dev_parent.pass_rate,
                detail=f"candidate {dev_candidate.pass_rate:.4f} vs parent {dev_parent.pass_rate:.4f} on dev",
            )
        )
    if target_executed_lines is not None:
        on_target = changed & set(target_executed_lines)
        checks.append(
            GateCheck(
                name="changed_lines_executed_on_target",
                passed=bool(on_target),
                detail=f"{len(on_target)} of {len(changed)} changed executable lines ran on the targeted failure cluster",
            )
        )
    return GateDecision(passed=all(check.passed for check in checks), checks=tuple(checks))
