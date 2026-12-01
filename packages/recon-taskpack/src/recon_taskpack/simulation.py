"""Offline simulated analyst: a deterministic stand-in for the task model.

It lets the whole system (runtime, verifier, trace store, evolution loop, console) run
in CI and on a laptop with no API key. It is a test double, not evidence: scores
produced with it say nothing about Claude and must never be reported as results.

The simulated analyst replays the lookups the reference solver needed, one tool call
per turn, then submits. It has three deterministic quirks, drawn per (seed, case):

* long cases need more turns than a short turn limit allows (harness-fixable);
* it sometimes answers in prose instead of calling the submit tool, and complies if
  told to submit (harness-fixable);
* it sometimes submits a wrong answer (a model limit no harness can fix).
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict

from recon_taskpack.models import Category
from recon_taskpack.solver import Solution, solve
from recon_taskpack.store import ReadOnlyStore
from recon_taskpack.tools import SUBMIT_TOOL

_CASE_ID = re.compile(r"case_id: (CASE-\d+)")


@dataclass(frozen=True)
class SimProfile:
    """Error rates of the simulated analyst."""

    prose_stop_rate: float = 0.25
    wrong_answer_rate: float = 0.12


PROFILES = {
    "task": SimProfile(),
    "transfer": SimProfile(prose_stop_rate=0.40, wrong_answer_rate=0.22),
}


def _draw(seed: int, case_id: str, quirk: str) -> float:
    digest = hashlib.sha256(f"{seed}:{case_id}:{quirk}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(str(b.get("text", "")) if isinstance(b, dict) else str(b) for b in content)


class SimulatedAnalyst(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    store: ReadOnlyStore
    seed: int = 0
    quirks: SimProfile = SimProfile()

    @property
    def _llm_type(self) -> str:
        return "simulated-analyst"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> SimulatedAnalyst:
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self._decide(messages)
        chars_in = sum(len(_text(m)) for m in messages)
        chars_out = len(_text(reply)) + sum(len(json.dumps(c["args"])) + 40 for c in reply.tool_calls)
        reply.usage_metadata = {
            "input_tokens": chars_in // 4 + 1,
            "output_tokens": chars_out // 4 + 1,
            "total_tokens": (chars_in + chars_out) // 4 + 2,
        }
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _decide(self, messages: list[BaseMessage]) -> AIMessage:
        humans = [m for m in messages if isinstance(m, HumanMessage)]
        match = next((m for m in (_CASE_ID.search(_text(h)) for h in humans) if m), None)
        case = self.store.case(match.group(1)) if match else None
        if case is None:
            return AIMessage(content="I cannot identify the case to resolve.")
        solution = solve(self.store, case)
        done = {
            (call["name"], json.dumps(call["args"], sort_keys=True)) for m in messages if isinstance(m, AIMessage) for call in m.tool_calls
        }
        # Like a careful analyst, re-read each matched ledger entry before concluding.
        plan = list(solution.lookups)
        plan += [
            ("get_ledger_entry", {"ledger_id": ledger_id})
            for ledger_id in solution.ledger
            if ("get_ledger_entry", {"ledger_id": ledger_id}) not in plan
        ]
        for index, (name, args) in enumerate(plan):
            if (name, json.dumps(args, sort_keys=True)) not in done:
                return self._call(name, args, f"lookup-{index}")
        case_id = case["case_id"]
        nudged = any(SUBMIT_TOOL in _text(h) for h in humans[1:])
        already_prose = any(isinstance(m, AIMessage) and not m.tool_calls for m in messages)
        if _draw(self.seed, case_id, "prose") < self.quirks.prose_stop_rate and not nudged:
            if already_prose:
                return AIMessage(content="As stated, my analysis is complete.")
            return AIMessage(content=f"My analysis points to {', '.join(solution.categories)}; the variance is explained.")
        attempts = sum(1 for m in messages if isinstance(m, AIMessage) for c in m.tool_calls if c["name"] == SUBMIT_TOOL)
        if attempts >= 3:
            return AIMessage(content="I could not record a resolution.")
        called = sorted({name for name, _ in done} - {SUBMIT_TOOL})
        return self._call(SUBMIT_TOOL, self._submission(case, solution, called), f"submit-{attempts}")

    @staticmethod
    def _call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"sim-{call_id}", "type": "tool_call"}])

    def _submission(self, case: dict[str, Any], solution: Solution, called: list[str]) -> dict[str, Any]:
        categories = list(solution.categories)
        matched = {"ledger": list(solution.ledger), "settlement": list(solution.settlement), "bank": list(solution.bank)}
        adjustment = solution.adjustment_minor
        if _draw(self.seed, case["case_id"], "wrong") < self.quirks.wrong_answer_rate:
            if categories == [Category.UNEXPLAINED.value]:
                # Forces a match on a case that should be escalated.
                categories, adjustment = [Category.FEE_NETTING.value], int(case["observed_variance_minor"])
            elif matched["ledger"]:
                matched["ledger"] = matched["ledger"][:-1]
            elif adjustment:
                adjustment += 1
            else:
                categories, matched, adjustment = [Category.UNEXPLAINED.value], {"ledger": [], "settlement": [], "bank": []}, 0
        return {
            "categories": categories,
            "matched": matched,
            "adjustment_minor": adjustment,
            "currency": case["currency"],
            "evidence": [
                {"tool": tool, "reference": case["case_id"], "note": "result used in the analysis"}
                for tool in (called or ["get_merchant_profile"])[:6]
            ],
            "confidence": "high" if categories != [Category.UNEXPLAINED.value] else "medium",
            "rationale": "; ".join(solution.notes) or "Records and computed amounts explain the variance exactly.",
        }
