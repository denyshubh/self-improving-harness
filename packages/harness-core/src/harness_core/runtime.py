"""Runs one case with one harness version: the task agent's runtime (F1, F5)."""

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

from harness_core.middleware import EpisodeLimits, EpisodeRecorder, HarnessMiddleware
from harness_core.session import HarnessSession
from harness_core.store import LoadedHarness
from harness_core.taskpack import Case, SubmissionSink, TaskPack
from harness_core.telemetry import ATTR_CASE_ID, ATTR_HARNESS_VERSION, ATTR_STOP_REASON, ATTR_TURN, agent_span


@dataclass(frozen=True)
class EpisodeResult:
    case_id: str
    harness_version: str
    submission: dict[str, Any] | None
    stop_reason: str
    turns: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    events: list[dict[str, Any]] = field(default_factory=list)
    hook_errors: list[dict[str, Any]] = field(default_factory=list)
    executed_lines: dict[str, list[int]] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def effective_limits(harness: LoadedHarness, runtime_limits: EpisodeLimits) -> EpisodeLimits:
    """The spec may tighten the runtime's ceilings but never loosen them (FR-8)."""
    budgets = harness.spec.budgets
    return EpisodeLimits(
        max_turns=min(runtime_limits.max_turns, budgets.max_turns),
        max_tokens=min(runtime_limits.max_tokens, budgets.max_tokens_per_case),
    )


def run_episode(
    *,
    model: BaseChatModel,
    model_name: str,
    taskpack: TaskPack,
    case: Case,
    harness: LoadedHarness,
    limits: EpisodeLimits,
    prompt_addendum: str = "",
    extra_middleware: Sequence[AgentMiddleware] = (),
    provider: str = "anthropic",
    request_model: str | None = None,
) -> EpisodeResult:
    """Run the task agent on one case. API errors propagate so the caller can retry them."""
    limits = effective_limits(harness, limits)
    sink = SubmissionSink()
    recorder = EpisodeRecorder()
    tools = list(taskpack.build_tools(case, sink))
    system_prompt = taskpack.system_prompt()
    if prompt_addendum.strip():
        system_prompt = f"{system_prompt}\n\n{prompt_addendum.strip()}"
    started = time.monotonic()
    with HarnessSession(harness) as session:
        middleware = HarnessMiddleware(
            session=session,
            recorder=recorder,
            limits=limits,
            case_payload=case.payload,
            case_id=case.case_id,
            sink=sink,
            submit_tool_name=taskpack.submit_tool_name,
            model_name=model_name,
            provider=provider,
            request_model=request_model or model_name,
        )
        agent = create_agent(model, tools, system_prompt=system_prompt, middleware=[middleware, *extra_middleware])
        with agent_span(
            taskpack.name,
            provider=provider,
            request_model=request_model or model_name,
            agent_version=harness.version_id,
            conversation_id=f"{case.case_id}-{uuid.uuid4().hex[:12]}",
            attributes={ATTR_CASE_ID: case.case_id, ATTR_HARNESS_VERSION: harness.version_id},
        ) as span:
            try:
                agent.invoke(
                    {"messages": [HumanMessage(content=taskpack.case_prompt(case))]},
                    config={"recursion_limit": 10 * limits.max_turns + 25},
                )
            except GraphRecursionError:
                recorder.stop("budget_exceeded:steps")
            if sink.submission is not None:
                # A submission accepted on the final tool call ends the run via the tools node.
                recorder.stop_reason = "submitted"
            span.set_attribute(ATTR_STOP_REASON, recorder.stop_reason or "ended")
            span.set_attribute(ATTR_TURN, recorder.turns)
        hook_errors = [error.as_dict() for error in session.errors]
    executed = session.executed_lines.as_dict()
    return EpisodeResult(
        case_id=case.case_id,
        harness_version=harness.version_id,
        submission=sink.submission,
        stop_reason=recorder.stop_reason or "ended",
        turns=recorder.turns,
        input_tokens=recorder.input_tokens,
        output_tokens=recorder.output_tokens,
        latency_s=round(time.monotonic() - started, 3),
        events=recorder.events,
        hook_errors=hook_errors,
        executed_lines=executed,
    )
