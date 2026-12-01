"""The neutral hook contract every harness module implements.

A harness is exactly four modules (``context``, ``control``, ``action``, ``verify``).
Each module is one Python file that may define any of four hook functions and nothing
else public. Hooks exchange plain JSON-compatible dictionaries so that module code
needs no imports from the host and can run in a separate, locked-down process.

Hook signatures and return values (``None`` always means "no change"):

``pre_turn(state)``
    Runs before every model call. May return ``{"messages": [...]}`` to replace the
    history the model sees, ``{"note": "..."}`` to append a reminder to the
    conversation, and/or ``{"stop": "reason"}`` to end the episode without another
    model call.

``pre_tool(state, call)``
    Runs before every tool call. May return ``{"args": {...}}`` to rewrite the
    arguments or ``{"block": "message"}`` to refuse the call; the message is returned
    to the model as the tool result.

``post_tool(state, call, result)``
    Runs after every tool call. May return ``{"content": "..."}`` to rewrite the tool
    output before it enters the history.

``pre_stop(state, submission)``
    Runs when the agent is about to stop: either it called the submit tool
    (``submission`` is the argument dict) or it answered without a tool call
    (``submission`` is ``None``). May return ``{"continue": "feedback"}`` to send the
    agent back to work.

``state`` is ``{"turn", "max_turns", "tokens_used", "max_tokens", "case", "messages",
"memory"}``. ``memory`` is a per-module dictionary that persists for one episode only.
"""

from dataclasses import dataclass, field
from typing import Any, Final

CONTRACT_VERSION: Final = 1

MODULE_NAMES: Final = ("context", "control", "action", "verify")
HOOK_NAMES: Final = ("pre_turn", "pre_tool", "post_tool", "pre_stop")
HOOK_ARITY: Final = {"pre_turn": 1, "pre_tool": 2, "post_tool": 3, "pre_stop": 2}

MAX_TEXT_CHARS: Final = 200_000
MAX_NOTE_CHARS: Final = 4_000

Message = dict[str, Any]
ToolCall = dict[str, Any]


class ContractViolation(ValueError):
    """A hook returned something the contract does not allow."""


@dataclass(frozen=True)
class PreTurnDecision:
    messages: list[Message] | None = None
    notes: tuple[str, ...] = ()
    stop: str | None = None
    touched: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreToolDecision:
    args: dict[str, Any]
    block: str | None = None
    touched: tuple[str, ...] = ()


@dataclass(frozen=True)
class PostToolDecision:
    content: str
    touched: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreStopDecision:
    feedback: str | None = None
    touched: tuple[str, ...] = ()


@dataclass
class HookError:
    """A hook that crashed, timed out or broke the contract. The runtime fails open."""

    module: str
    hook: str
    error: str
    turn: int = -1

    def as_dict(self) -> dict[str, Any]:
        return {"module": self.module, "hook": self.hook, "error": self.error, "turn": self.turn}


@dataclass
class ExecutedLines:
    """Line numbers of module files executed during an episode, keyed by file name."""

    by_file: dict[str, set[int]] = field(default_factory=dict)

    def merge(self, lines: dict[str, list[int]] | None) -> None:
        for name, numbers in (lines or {}).items():
            self.by_file.setdefault(name, set()).update(int(n) for n in numbers)

    def as_dict(self) -> dict[str, list[int]]:
        return {name: sorted(numbers) for name, numbers in sorted(self.by_file.items())}


def _require_dict(result: Any, hook: str) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise ContractViolation(f"{hook} must return a dict or None, got {type(result).__name__}")
    return result


def _require_text(value: Any, what: str, limit: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractViolation(f"{what} must be a non-empty string")
    if len(value) > limit:
        raise ContractViolation(f"{what} exceeds {limit} characters")
    return value


def _unknown_keys(result: dict[str, Any], allowed: set[str], hook: str) -> None:
    extra = set(result) - allowed
    if extra:
        raise ContractViolation(f"{hook} returned unknown keys: {sorted(extra)}")


def validate_messages(messages: Any) -> list[Message]:
    """Check a replacement history is well formed and safe to send to a chat model.

    Every assistant tool call must be answered by the tool messages that directly
    follow it, tool messages may appear nowhere else, and the history must end on a
    user or tool message (no assistant prefill).
    """
    if not isinstance(messages, list) or not messages:
        raise ContractViolation("messages must be a non-empty list")
    pending: set[str] = set()
    cleaned: list[Message] = []
    for index, raw in enumerate(messages):
        if not isinstance(raw, dict):
            raise ContractViolation(f"messages[{index}] must be a dict")
        role = raw.get("role")
        content = raw.get("content", "")
        if not isinstance(content, str) or len(content) > MAX_TEXT_CHARS:
            raise ContractViolation(f"messages[{index}].content must be a string within limits")
        if role == "tool":
            call_id = raw.get("tool_call_id")
            if call_id not in pending:
                raise ContractViolation(f"messages[{index}] answers an unknown tool call")
            pending.discard(call_id)
            cleaned.append(
                {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": call_id,
                    "name": str(raw.get("name", "")),
                    "status": "error" if raw.get("status") == "error" else "success",
                }
            )
            continue
        if pending:
            raise ContractViolation(f"messages[{index}] appears before all tool calls are answered")
        if role == "user":
            if index and not content.strip():
                raise ContractViolation(f"messages[{index}] is an empty user message")
            cleaned.append({"role": "user", "content": content})
        elif role == "assistant":
            calls = raw.get("tool_calls") or []
            if not isinstance(calls, list):
                raise ContractViolation(f"messages[{index}].tool_calls must be a list")
            clean_calls: list[ToolCall] = []
            for call in calls:
                if (
                    not isinstance(call, dict)
                    or not isinstance(call.get("id"), str)
                    or not isinstance(call.get("name"), str)
                    or not isinstance(call.get("args"), dict)
                ):
                    raise ContractViolation(f"messages[{index}] has a malformed tool call")
                if call["id"] in pending:
                    raise ContractViolation(f"messages[{index}] repeats a tool call id")
                pending.add(call["id"])
                clean_calls.append({"id": call["id"], "name": call["name"], "args": call["args"]})
            if not content.strip() and not clean_calls:
                raise ContractViolation(f"messages[{index}] is an empty assistant message")
            cleaned.append({"role": "assistant", "content": content, "tool_calls": clean_calls})
        else:
            raise ContractViolation(f"messages[{index}].role {role!r} is not allowed")
    if pending:
        raise ContractViolation("history ends with unanswered tool calls")
    if cleaned[0]["role"] != "user":
        raise ContractViolation("history must start with a user message")
    if cleaned[-1]["role"] == "assistant":
        raise ContractViolation("history must not end with an assistant message")
    return cleaned


def parse_pre_turn(result: Any) -> tuple[list[Message] | None, str | None, str | None]:
    result = _require_dict(result, "pre_turn")
    _unknown_keys(result, {"messages", "note", "stop"}, "pre_turn")
    messages = validate_messages(result["messages"]) if "messages" in result else None
    note = _require_text(result["note"], "pre_turn note", MAX_NOTE_CHARS) if "note" in result else None
    stop = _require_text(result["stop"], "pre_turn stop", 200) if "stop" in result else None
    return messages, note, stop


def parse_pre_tool(result: Any) -> tuple[dict[str, Any] | None, str | None]:
    result = _require_dict(result, "pre_tool")
    _unknown_keys(result, {"args", "block"}, "pre_tool")
    args = result.get("args")
    if "args" in result and not isinstance(args, dict):
        raise ContractViolation("pre_tool args must be a dict")
    block = _require_text(result["block"], "pre_tool block", MAX_NOTE_CHARS) if "block" in result else None
    return args, block


def parse_post_tool(result: Any) -> str:
    result = _require_dict(result, "post_tool")
    _unknown_keys(result, {"content"}, "post_tool")
    content = result.get("content")
    if not isinstance(content, str) or len(content) > MAX_TEXT_CHARS:
        raise ContractViolation("post_tool content must be a string within limits")
    return content


def parse_pre_stop(result: Any) -> str:
    result = _require_dict(result, "pre_stop")
    _unknown_keys(result, {"continue"}, "pre_stop")
    return _require_text(result.get("continue"), "pre_stop continue", MAX_NOTE_CHARS)
