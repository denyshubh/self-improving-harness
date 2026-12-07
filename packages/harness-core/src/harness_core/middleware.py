"""Compiles the neutral hook contract to LangChain agent middleware (FR-5).

Mapping:

==============  ==========================================================
Contract hook   LangChain middleware hook
==============  ==========================================================
``pre_turn``    ``before_model`` (stop, notes) + ``wrap_model_call`` (view)
``pre_tool``    ``wrap_tool_call`` before the tool runs
``post_tool``   ``wrap_tool_call`` after the tool runs
``pre_stop``    ``wrap_tool_call`` for the submit tool, ``after_model`` for
                a reply with no tool call
==============  ==========================================================

Budgets (max turns, max tokens) are checked here, in host code, before any module
hook runs, so a module cannot raise them (FR-8).

History editing and thinking blocks: Claude binds each thinking block to the exact
conversation prefix that produced it, and rejects replayed blocks after earlier turns
change. While no module has rewritten the history the adapter sends it untouched
(append-only, cache friendly). From the first rewrite onward it sends a text and
tool-call only view with every thinking block removed, which is the documented
compatible form. Notes and stop feedback are appended to the real history rather
than injected per request, for the same reason.
"""

import threading
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware.types import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from opentelemetry.trace import Span

from harness_core.contract import Message
from harness_core.session import HarnessSession
from harness_core.taskpack import SubmissionSink
from harness_core.telemetry import (
    ATTR_CASE_ID,
    ATTR_HARNESS_VERSION,
    ATTR_MODULE,
    ATTR_TOOL_STATUS,
    ATTR_TURN,
    ChatCall,
    chat_span,
    mark_error,
    tool_span,
)

EVENT_TEXT_LIMIT = 20_000


@dataclass(frozen=True)
class EpisodeLimits:
    max_turns: int
    max_tokens: int


@dataclass
class EpisodeRecorder:
    """Mutable record of one episode: counters plus the trajectory written to the trace store."""

    events: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str | None = None
    history_rewritten: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, event: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(event)

    def stop(self, reason: str) -> None:
        with self._lock:
            if self.stop_reason is None:
                self.stop_reason = reason


def _clip(text: str) -> str:
    return text if len(text) <= EVENT_TEXT_LIMIT else text[:EVENT_TEXT_LIMIT] + "…[clipped]"


def message_text(content: Any) -> str:
    """Visible text of a message; thinking and other non-text blocks are dropped."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def usage_tokens(messages: Any) -> int:
    """Input plus output tokens reported on the AI messages in ``messages``."""
    total = 0
    for message in messages:
        usage = getattr(message, "usage_metadata", None) if isinstance(message, AIMessage) else None
        if usage:
            total += int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    return total


def to_neutral(messages: list[AnyMessage]) -> list[Message]:
    out: list[Message] = []
    for message in messages:
        if isinstance(message, SystemMessage):
            continue
        if isinstance(message, AIMessage):
            calls = [{"id": str(c.get("id") or ""), "name": c["name"], "args": dict(c.get("args") or {})} for c in message.tool_calls]
            out.append({"role": "assistant", "content": message_text(message.content), "tool_calls": calls})
        elif isinstance(message, ToolMessage):
            out.append(
                {
                    "role": "tool",
                    "content": message_text(message.content),
                    "tool_call_id": message.tool_call_id,
                    "name": message.name or "",
                    "status": message.status,
                }
            )
        else:
            out.append({"role": "user", "content": message_text(message.content)})
    return out


def from_neutral(messages: list[Message]) -> list[AnyMessage]:
    out: list[AnyMessage] = []
    for message in messages:
        role = message["role"]
        if role == "assistant":
            calls = [{"id": c["id"], "name": c["name"], "args": c["args"], "type": "tool_call"} for c in message.get("tool_calls", [])]
            out.append(AIMessage(content=message.get("content", ""), tool_calls=calls))
        elif role == "tool":
            out.append(
                ToolMessage(
                    content=message.get("content", ""),
                    tool_call_id=message["tool_call_id"],
                    name=message.get("name") or None,
                    status="error" if message.get("status") == "error" else "success",
                )
            )
        else:
            out.append(HumanMessage(content=message.get("content", "")))
    return out


class HarnessMiddleware(AgentMiddleware):
    """One instance per episode: enforces budgets and routes hooks to the harness session."""

    def __init__(
        self,
        *,
        session: HarnessSession,
        recorder: EpisodeRecorder,
        limits: EpisodeLimits,
        case_payload: dict[str, Any],
        case_id: str,
        sink: SubmissionSink,
        submit_tool_name: str,
        model_name: str,
        provider: str = "anthropic",
        request_model: str | None = None,
    ) -> None:
        super().__init__()
        self.tools = []
        self._session = session
        self._rec = recorder
        self._limits = limits
        self._case = case_payload
        self._sink = sink
        self._submit = submit_tool_name
        self._view: list[Message] | None = None
        self._refused = False
        self._provider = provider
        self._request_model = request_model or model_name
        self._attrs = {ATTR_HARNESS_VERSION: session.harness.version_id, ATTR_CASE_ID: case_id}

    def _state(self, messages: list[Message]) -> dict[str, Any]:
        return {
            "turn": self._rec.turns,
            "max_turns": self._limits.max_turns,
            "tokens_used": self._rec.total_tokens,
            "max_tokens": self._limits.max_tokens,
            "case": self._case,
            "messages": messages,
        }

    def _end(self, reason: str) -> dict[str, Any]:
        self._rec.stop(reason)
        self._rec.add({"type": "stop", "turn": self._rec.turns, "reason": reason})
        return {"jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self._sink.submission is not None:
            return self._end("submitted")
        if self._rec.turns >= self._limits.max_turns:
            return self._end("budget_exceeded:max_turns")
        if self._rec.total_tokens >= self._limits.max_tokens:
            return self._end("budget_exceeded:max_tokens")
        decision = self._session.pre_turn(self._state(to_neutral(state["messages"])))
        if decision.touched:
            self._rec.add(
                {
                    "type": "hook",
                    "hook": "pre_turn",
                    "turn": self._rec.turns,
                    "modules": list(decision.touched),
                    "rewrote_history": decision.messages is not None,
                    "notes": [_clip(n) for n in decision.notes],
                    "stop": decision.stop,
                }
            )
        if decision.stop:
            return self._end(f"harness_stop:{decision.stop}")
        self._view = decision.messages
        if decision.notes:
            note = "\n\n".join(decision.notes)
            if self._view is not None:
                self._view = [*self._view, {"role": "user", "content": note}]
            return {"messages": [HumanMessage(content=note)]}
        return None

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        if self._view is not None:
            self._rec.history_rewritten = True
            request = request.override(messages=from_neutral(self._view))
            self._view = None
        elif self._rec.history_rewritten:
            request = request.override(messages=from_neutral(to_neutral(request.messages)))
        turn = self._rec.turns
        with chat_span(self._provider, self._request_model, {**self._attrs, ATTR_TURN: turn}) as chat:
            response = handler(request)
            ai = response_message(response)
            tokens_in, tokens_out = finish_chat(chat, ai)
        self._rec.turns += 1
        self._rec.input_tokens += tokens_in
        self._rec.output_tokens += tokens_out
        stop_reason = (ai.response_metadata or {}).get("stop_reason") if ai is not None else None
        self._refused = stop_reason == "refusal"
        self._rec.add(
            {
                "type": "model",
                "turn": turn,
                "messages_seen": len(request.messages),
                "text": _clip(message_text(ai.content)) if ai is not None else "",
                "tool_calls": [{"name": c["name"], "args": c.get("args", {})} for c in (ai.tool_calls if ai else [])],
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "stop_reason": stop_reason,
            }
        )
        return response

    @hook_config(can_jump_to=["model", "end"])
    def after_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self._refused:
            return self._end("refusal")
        messages = state["messages"]
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage) or last.tool_calls:
            return None
        decision = self._session.pre_stop(self._state(to_neutral(messages)), None)
        if decision.feedback:
            self._rec.add(
                {
                    "type": "hook",
                    "hook": "pre_stop",
                    "turn": self._rec.turns,
                    "modules": list(decision.touched),
                    "feedback": _clip(decision.feedback),
                }
            )
            return {"messages": [HumanMessage(content=decision.feedback)], "jump_to": "model"}
        self._rec.stop("model_stop")
        return None

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        name, call_id = call["name"], str(call.get("id") or "")
        args = dict(call.get("args") or {})
        raw_state = request.state if isinstance(request.state, dict) else {}
        state = self._state(to_neutral(list(raw_state.get("messages", []))))
        neutral_call = {"id": call_id, "name": name, "args": args}
        event: dict[str, Any] = {"type": "tool", "turn": self._rec.turns, "name": name, "args": args, "modules": []}
        with tool_span(name, call_id or None, {**self._attrs, ATTR_TURN: self._rec.turns}) as span:
            pre = self._session.pre_tool(state, neutral_call)
            event["modules"] += list(pre.touched)
            if pre.block:
                event.update(status="blocked", content=_clip(pre.block))
                return self._finish_tool(span, event, ToolMessage(pre.block, tool_call_id=call_id, name=name, status="error"))
            if pre.args != args:
                event["rewritten_args"] = pre.args
                neutral_call = {**neutral_call, "args": pre.args}
                request = request.override(tool_call={**call, "args": pre.args})
            if name == self._submit:
                stop = self._session.pre_stop(state, pre.args)
                if stop.feedback:
                    event["modules"] += list(stop.touched)
                    event.update(status="held", content=_clip(stop.feedback))
                    return self._finish_tool(span, event, ToolMessage(stop.feedback, tool_call_id=call_id, name=name, status="error"))
            self._sink.note_tool_call(name)
            result = handler(request)
            if isinstance(result, ToolMessage):
                content = message_text(result.content)
                post = self._session.post_tool(state, neutral_call, {"content": content, "status": result.status})
                event["modules"] += list(post.touched)
                event["raw_chars"] = len(content)
                if post.content != content:
                    result = result.model_copy(update={"content": post.content})
                event.update(status=result.status, content=_clip(post.content))
            else:
                event.update(status="command", content="")
            return self._finish_tool(span, event, result)

    def _finish_tool(self, span: Span, event: dict[str, Any], result: Any) -> Any:
        span.set_attribute(ATTR_MODULE, ",".join(dict.fromkeys(event["modules"])) or "none")
        span.set_attribute(ATTR_TOOL_STATUS, str(event.get("status")))
        if event.get("status") == "error":
            mark_error(span, "tool_error")
        self._rec.add(event)
        return result


def response_message(response: Any) -> AIMessage | None:
    """The AI message in a model-call response (a ModelResponse or a bare message)."""
    result = getattr(response, "result", None) or [response]
    return next((m for m in result if isinstance(m, AIMessage)), None)


def finish_chat(chat: ChatCall, ai: AIMessage | None) -> tuple[int, int]:
    """Record what a model response reported on its ``chat`` span. Returns input and output tokens."""
    usage: dict[str, Any] = dict((ai.usage_metadata if ai is not None else None) or {})
    tokens_in, tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    details = dict(usage.get("input_token_details") or {})
    metadata = dict((ai.response_metadata if ai is not None else None) or {})
    stop_reason = metadata.get("stop_reason") or metadata.get("finish_reason")
    chat.finish(
        response_model=metadata.get("model_name") or metadata.get("model"),
        response_id=metadata.get("id") or (ai.id if ai is not None else None),
        finish_reasons=[str(stop_reason)] if stop_reason else [],
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cache_read_tokens=details.get("cache_read"),
        cache_creation_tokens=details.get("cache_creation"),
    )
    return tokens_in, tokens_out


class GenAITelemetryMiddleware(AgentMiddleware):
    """``chat`` and ``execute_tool`` spans, per the GenAI conventions, for any LangChain agent.

    The task agent gets these from :class:`HarnessMiddleware`; the optimizer agents
    (diagnoser, proposer, rewriter) add this one.
    """

    def __init__(self, *, provider: str, request_model: str, attributes: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.tools = []
        self._provider = provider
        self._request_model = request_model
        self._attrs = dict(attributes or {})

    def wrap_model_call(self, request: Any, handler: Any) -> Any:
        with chat_span(self._provider, self._request_model, self._attrs) as chat:
            response = handler(request)
            finish_chat(chat, response_message(response))
        return response

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        call = request.tool_call
        with tool_span(call["name"], str(call.get("id") or "") or None, self._attrs) as span:
            result = handler(request)
            if isinstance(result, ToolMessage) and result.status == "error":
                mark_error(span, "tool_error")
        return result
