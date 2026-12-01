"""Offline stand-in for the optimizer model. A test double, never evidence.

It drives the real proposer agent, tools and checks with two canned repairs so the
whole evolution loop can run without an API key: raising a fixed turn limit in the
control module, and making the verify module send the agent back when it stops
without submitting. Any other request ends without an edit, which the loop records as
a failed proposal.
"""

import json
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_TARGET = re.compile(r"target_module: (\w+)\ntarget_file: (\S+)")
_LIMIT = re.compile(r"^(TURN_LIMIT\s*=\s*)(\d+)", re.MULTILINE)

_VERIFY_REPAIR = '''\
"""Verify module: an agent that stops without submitting is sent back, at most twice."""

MAX_NUDGES = 2


def pre_stop(state, submission):
    nudges = state["memory"].get("nudges", 0)
    if submission is None and nudges < MAX_NUDGES:
        state["memory"]["nudges"] = nudges + 1
        return {"continue": "You have not submitted a resolution. Call submit_resolution now."}
    return None
'''


def _text(message: BaseMessage) -> str:
    return message.content if isinstance(message.content, str) else json.dumps(message.content)


class SimulatedOptimizer(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "simulated-optimizer"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> SimulatedOptimizer:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self._decide(messages)
        size = sum(len(_text(m)) for m in messages)
        reply.usage_metadata = {"input_tokens": size // 4 + 1, "output_tokens": 60, "total_tokens": size // 4 + 61}
        reply.response_metadata = {"model_name": "simulated-optimizer"}
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        brief = next((m for m in messages if isinstance(m, HumanMessage)), None)
        target = _TARGET.search(_text(brief)) if brief else None
        if target is None:
            return AIMessage(content="No edit proposed.")
        module, filename = target.groups()
        results = {m.name: _text(m) for m in messages if isinstance(m, ToolMessage)}
        if isinstance(messages[-1], HumanMessage) and messages[-1] is not brief:
            return AIMessage(content="The canned repair was rejected; no further edit available.")
        if "read_file" not in results:
            return self._call("read_file", {"name": filename}, 1)
        if "write_module" not in results:
            current = results["read_file"]
            if module == "control" and _LIMIT.search(current):
                patched = _LIMIT.sub(lambda m: f"{m.group(1)}{int(m.group(2)) * 2}", current, count=1)
            elif module == "verify":
                patched = _VERIFY_REPAIR
            else:
                return AIMessage(content=f"No canned repair exists for the {module} module.")
            return self._call("write_module", {"content": patched}, 2)
        if "run_checks" not in results:
            return self._call("run_checks", {}, 3)
        return AIMessage(
            content=f"Edited the {module} module to address the diagnosed stop behaviour. Checks: {results['run_checks'][:120]}"
        )

    @staticmethod
    def _call(name: str, args: dict[str, Any], index: int) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"opt-{index}", "type": "tool_call"}])
