"""Composes the four modules' hooks for one episode.

Modules run in the fixed order context -> control -> action -> verify. Composition and
validation happen here, in trusted host code; the sandbox only ever executes one hook
of one module at a time. Any hook that crashes, times out or breaks the contract is
recorded and skipped (fail open): the runtime budgets still bound the episode.
"""

from typing import Any, Self

from harness_core.contract import (
    MODULE_NAMES,
    ContractViolation,
    ExecutedLines,
    HookError,
    Message,
    PostToolDecision,
    PreStopDecision,
    PreToolDecision,
    PreTurnDecision,
    parse_post_tool,
    parse_pre_stop,
    parse_pre_tool,
    parse_pre_turn,
)
from harness_core.sandbox.host import SandboxError, SandboxProcess
from harness_core.store import LoadedHarness


class HarnessSession:
    def __init__(self, harness: LoadedHarness, *, hook_timeout_s: float | None = None) -> None:
        self.harness = harness
        spec = harness.spec
        timeout = spec.budgets.hook_timeout_s
        if hook_timeout_s is not None:
            timeout = min(timeout, hook_timeout_s)
        self._sandbox = SandboxProcess(harness.path, dict(spec.modules), spec.allowed_imports, hook_timeout_s=timeout)
        self.errors: list[HookError] = []
        self._turn = -1

    def __enter__(self) -> Self:
        try:
            self._sandbox.start()
        except SandboxError as exc:
            self.errors.append(HookError("*", "load", str(exc)))
        for module, error in self._sandbox.load_errors.items():
            self.errors.append(HookError(module, "load", error))
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._sandbox.close()

    @property
    def executed_lines(self) -> ExecutedLines:
        return self._sandbox.executed

    def _modules_with(self, hook: str) -> list[str]:
        return [m for m in MODULE_NAMES if hook in self._sandbox.hooks.get(m, ())]

    def _invoke(self, module: str, hook: str, args: list[Any]) -> Any:
        if self._sandbox.dead_reason is not None:
            return None
        try:
            reply = self._sandbox.call(module, hook, args)
        except SandboxError as exc:
            self.errors.append(HookError(module, hook, str(exc), self._turn))
            return None
        if not reply.ok:
            self.errors.append(HookError(module, hook, reply.error or "error", self._turn))
            return None
        return reply.result

    def _violation(self, module: str, hook: str, exc: ContractViolation) -> None:
        self.errors.append(HookError(module, hook, f"contract violation: {exc}", self._turn))

    def pre_turn(self, state: dict[str, Any]) -> PreTurnDecision:
        self._turn = int(state.get("turn", -1))
        messages: list[Message] | None = None
        notes: list[str] = []
        touched: list[str] = []
        for module in self._modules_with("pre_turn"):
            current = dict(state)
            if messages is not None:
                current["messages"] = messages
            raw = self._invoke(module, "pre_turn", [current])
            if raw is None:
                continue
            try:
                new_messages, note, stop = parse_pre_turn(raw)
            except ContractViolation as exc:
                self._violation(module, "pre_turn", exc)
                continue
            touched.append(module)
            if new_messages is not None:
                messages = new_messages
            if note:
                notes.append(note)
            if stop:
                return PreTurnDecision(messages, tuple(notes), stop, tuple(touched))
        return PreTurnDecision(messages, tuple(notes), None, tuple(touched))

    def pre_tool(self, state: dict[str, Any], call: dict[str, Any]) -> PreToolDecision:
        args = dict(call["args"])
        touched: list[str] = []
        for module in self._modules_with("pre_tool"):
            raw = self._invoke(module, "pre_tool", [dict(state), {**call, "args": args}])
            if raw is None:
                continue
            try:
                new_args, block = parse_pre_tool(raw)
            except ContractViolation as exc:
                self._violation(module, "pre_tool", exc)
                continue
            touched.append(module)
            if block:
                return PreToolDecision(args, block, tuple(touched))
            if new_args is not None:
                args = new_args
        return PreToolDecision(args, None, tuple(touched))

    def post_tool(self, state: dict[str, Any], call: dict[str, Any], result: dict[str, Any]) -> PostToolDecision:
        content = str(result["content"])
        touched: list[str] = []
        for module in self._modules_with("post_tool"):
            raw = self._invoke(module, "post_tool", [dict(state), call, {**result, "content": content}])
            if raw is None:
                continue
            try:
                content = parse_post_tool(raw)
            except ContractViolation as exc:
                self._violation(module, "post_tool", exc)
                continue
            touched.append(module)
        return PostToolDecision(content, tuple(touched))

    def pre_stop(self, state: dict[str, Any], submission: dict[str, Any] | None) -> PreStopDecision:
        for module in self._modules_with("pre_stop"):
            raw = self._invoke(module, "pre_stop", [dict(state), submission])
            if raw is None:
                continue
            try:
                feedback = parse_pre_stop(raw)
            except ContractViolation as exc:
                self._violation(module, "pre_stop", exc)
                continue
            return PreStopDecision(feedback, (module,))
        return PreStopDecision()
