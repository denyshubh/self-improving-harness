"""Baselines for honest comparison (F14, FR-27). All run on the same splits and seeds.

* ``seed``: the frozen seed harness.
* ``best_of_n``: N independent seed-harness rollouts per case, majority vote on the
  submission, with N matched to the evolved harness's compute.
* ``reflection``: prompt-only reflection. The optimizer model writes guidance appended
  to the system prompt; the harness code never changes.
* ``ungated``: the paper's unconstrained full-harness rewrite. One optimizer session
  may rewrite all four modules at once, with no diff budget, no blocklist and no
  promotion gate (only the checks needed to load and run the code). The runtime's
  per-case budgets still bind (FR-8): they are a safety limit, not a gate.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from controlplane.metrics import SplitStats, compute_stats
from controlplane.traces import RolloutRecord
from evolve.diagnoser import condense, diagnose
from evolve.proposer import rewrite_harness
from evolve.runner import RolloutRequest
from evolve.services import Services
from evolve.trace_tools import TraceExplorer
from harness_core.middleware import finish_chat, message_text, usage_tokens
from harness_core.store import HarnessRejected
from harness_core.taskpack import split_roles
from harness_core.telemetry import chat_span

log = logging.getLogger(__name__)

VOTE_MARKER = "[best-of-n vote]"
REFLECTION_ROUNDS = 3
MAX_ADDENDUM_CHARS = 4_000


@dataclass
class MethodResult:
    name: str
    harness_version: str
    prompt_addendum: str = ""
    search_tokens: int = 0
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def seeds(services: Services) -> tuple[int, ...]:
    return tuple(range(services.settings.runner.n_seeds))


def evaluate(
    services: Services, run_id: str, version: str, split: str, *, role: str = "task", addendum: str = "", purpose: str = "report"
) -> tuple[SplitStats, list[RolloutRecord], int]:
    """Score one harness version on one split. Returns stats, rollouts and newly spent tokens."""
    batch = services.runner.run(
        RolloutRequest(
            run_id=run_id,
            purpose=purpose,
            harness_version=version,
            split=split,
            seeds=seeds(services),
            model_role=role,
            prompt_addendum=addendum,
        )
    )
    return compute_stats(batch.records), batch.records, batch.new_tokens


def matched_n(seed_tokens_per_case: float, evolved_tokens_per_case: float, search_tokens: int, horizon: int, max_n: int) -> int:
    """N whose compute per case matches the evolved harness, with search cost spread over ``horizon`` cases."""
    if seed_tokens_per_case <= 0:
        return 1
    return max(1, min(max_n, round((evolved_tokens_per_case + search_tokens / horizon) / seed_tokens_per_case)))


def best_of_n(services: Services, run_id: str, version: str, split: str, n: int) -> SplitStats:
    """Majority vote over N rollouts per case. One voted record per (case, seed) is written to the trace store."""
    model_name = services.models.name("task")
    voted: list[RolloutRecord] = []
    for seed in seeds(services):
        member_seeds = tuple(10_000 + seed * 100 + index for index in range(n))
        batch = services.runner.run(
            RolloutRequest(run_id=run_id, purpose="baseline:best_of_n:member", harness_version=version, split=split, seeds=member_seeds)
        )
        by_case: dict[str, list[RolloutRecord]] = {}
        for record in batch.records:
            by_case.setdefault(record.case_id, []).append(record)
        for case_id, members in sorted(by_case.items()):
            members.sort(key=lambda r: r.seed)
            ballots = [json.dumps(_vote_key(r.submission), sort_keys=True) for r in members]
            winner_key = Counter(ballots).most_common(1)[0][0]
            winner = members[ballots.index(winner_key)]
            verdict = services.verifier.verify(case_id, winner.submission, winner.stop_reason)
            voted.append(
                services.traces.record(
                    winner.model_copy(
                        update={
                            "run_id": run_id,
                            "purpose": "baseline:best_of_n",
                            "seed": seed,
                            "model": model_name,
                            "prompt_addendum": f"{VOTE_MARKER} n={n}",
                            "passed": verdict.passed,
                            "reason": verdict.reason,
                            "detail": verdict.detail,
                            "force_match": verdict.force_match,
                            "input_tokens": sum(m.input_tokens for m in members),
                            "output_tokens": sum(m.output_tokens for m in members),
                            "latency_s": sum(m.latency_s for m in members),
                            "events": [],
                            "seq": None,
                            "ts": None,
                        }
                    )
                )
            )
    return compute_stats(voted)


def _vote_key(submission: dict[str, Any] | None) -> Any:
    if submission is None:
        return None
    matched = submission.get("matched", {})
    return {
        "categories": sorted(submission.get("categories", [])),
        "matched": {key: sorted(matched.get(key, [])) for key in sorted(matched)},
        "adjustment_minor": submission.get("adjustment_minor"),
    }


REFLECTION_PROMPT = """\
You improve an AI agent by writing extra guidance that is appended to its system \
prompt. You cannot change its tools or code. You are shown its current extra guidance \
and condensed examples of tasks it failed. Reply with the complete new guidance only: \
short, general working rules that would prevent these failures. Do not mention \
specific case, merchant or record IDs, specific amounts, or how answers are scored.
"""


def prompt_reflection(services: Services, run_id: str, version: str) -> MethodResult:
    """Greedy prompt-only reflection: keep a new addendum only if validation improves."""
    result = MethodResult("reflection", version)
    roles = split_roles(services.taskpack)
    handle = services.models.get("optimizer")
    best_stats, _, tokens = evaluate(services, run_id, version, roles.validation, purpose="baseline:reflection")
    result.search_tokens += tokens
    for round_index in range(REFLECTION_ROUNDS):
        _, records, tokens = evaluate(services, run_id, version, roles.dev, addendum=result.prompt_addendum, purpose="baseline:reflection")
        result.search_tokens += tokens
        failures = [condense(r, max_steps=16) for r in records if not r.passed][:8]
        if not failures:
            break
        with chat_span(handle.provider, handle.model_id) as chat:
            reply = handle.model.invoke(
                [
                    SystemMessage(content=REFLECTION_PROMPT),
                    HumanMessage(content=json.dumps({"current_guidance": result.prompt_addendum, "failed_examples": failures}, indent=1)),
                ]
            )
            finish_chat(chat, reply if isinstance(reply, AIMessage) else None)
        result.search_tokens += usage_tokens([reply])
        candidate = message_text(reply.content).strip()[:MAX_ADDENDUM_CHARS]
        if not candidate or candidate == result.prompt_addendum:
            break
        stats, _, tokens = evaluate(services, run_id, version, roles.validation, addendum=candidate, purpose="baseline:reflection")
        result.search_tokens += tokens
        if stats.pass_rate > best_stats.pass_rate:
            best_stats, result.prompt_addendum = stats, candidate
            result.notes.append(f"round {round_index}: accepted, validation {stats.pass_rate:.3f}")
        else:
            result.notes.append(f"round {round_index}: rejected, validation {stats.pass_rate:.3f}")
    return result


def ungated_rewrite(services: Services, run_id: str, version: str) -> MethodResult:
    """One optimizer session rewrites any or all modules at once, with no budget, blocklist or gate."""
    result = MethodResult("ungated", version)
    dev = split_roles(services.taskpack).dev
    _, records, tokens = evaluate(services, run_id, version, dev, purpose="baseline:ungated")
    result.search_tokens += tokens
    harness = services.harnesses.get(version)
    evolution = services.settings.evolution
    clusters, evidence, tokens = diagnose(
        records=records, history=[], harness=harness, max_clusters=evolution.max_clusters, mode=evolution.diagnoser,
        handle=services.models.get("optimizer") if evolution.diagnoser == "llm" else None,
        max_model_calls=evolution.diagnoser_max_model_calls,
    )  # fmt: skip
    result.search_tokens += tokens
    if not clusters:
        result.notes.append("no failures to work from")
        return result
    rewrite = rewrite_harness(
        harness=harness, clusters=clusters, evidence=evidence, submit_tool_name=services.taskpack.submit_tool_name,
        handle=services.models.get("optimizer"), max_model_calls=evolution.proposer_max_model_calls,
        explorer=TraceExplorer(records, version),
    )  # fmt: skip
    result.search_tokens += rewrite.tokens
    if not rewrite.ok:
        result.notes.append(f"no usable rewrite ({'; '.join(rewrite.report.issues[:2])})")
        return result
    try:
        child = services.harnesses.put(harness.spec.child(harness.version_id), rewrite.sources)
    except HarnessRejected as exc:
        result.notes.append(f"rejected by static checks ({exc})")
        return result
    changed = sorted(name for name, text in rewrite.sources.items() if text != harness.sources.get(name))
    services.registry.register_version(
        child.version_id, parent_id=harness.version_id, module=None, diff=rewrite.report.diff,
        diagnosis={"baseline": "ungated full rewrite", "files": changed, "summary": rewrite.summary}, actor="baseline:ungated", run_id=run_id,
    )  # fmt: skip
    result.notes.append(f"rewrote {', '.join(changed)} at once ({rewrite.report.changed_lines} changed lines)")
    result.harness_version = child.version_id
    return result
