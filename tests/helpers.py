"""Shared test doubles."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict


def call(name: str, args: dict[str, Any], call_id: str = "t1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


class ScriptedModel(BaseChatModel):
    """Replays a list of replies, or calls ``decide(messages)``; records what it was shown."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    script: list[Any] = []  # noqa: RUF012 - pydantic copies field defaults per instance
    decide: Callable[[list[BaseMessage]], AIMessage] | None = None
    seen: list[list[BaseMessage]] = []  # noqa: RUF012
    tokens_per_call: int = 100

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.seen.append(list(messages))
        if self.decide is not None:
            reply = self.decide(messages)
        elif self.script:
            reply = self.script.pop(0)
        else:
            reply = AIMessage(content="done")
        if isinstance(reply, Exception):
            raise reply
        reply = reply.model_copy()
        reply.usage_metadata = {"input_tokens": self.tokens_per_call, "output_tokens": 10, "total_tokens": self.tokens_per_call + 10}
        return ChatResult(generations=[ChatGeneration(message=reply)])


VALID_SUBMISSION: dict[str, Any] = {
    "categories": ["unexplained_variance"],
    "matched": {"ledger": [], "settlement": [], "bank": []},
    "adjustment_minor": 0,
    "currency": "USD",
    "evidence": [{"tool": "get_merchant_profile", "reference": "MER", "note": "profile read"}],
    "confidence": "low",
    "rationale": "nothing explains it",
}
