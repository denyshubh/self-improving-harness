# 0003: Neutral hook contract, compiled to one LangChain middleware

**Status:** Accepted, 2026-11-30

## Context
FR-5: exactly four modules, each implementing only `pre_turn`, `pre_tool`, `post_tool`
and `pre_stop`, compiled to LangChain middleware. The modules are rewritten by a model
and must run outside the host process.

## Decision
- Hooks exchange **plain JSON dictionaries**, not LangChain objects. A module needs no
  host imports, which keeps the sandbox boundary a pipe carrying JSON.
- Modules run in the fixed order context, control, action, verify. Composition and
  validation happen in host code (`HarnessSession`), one hook of one module per call.
- One `HarnessMiddleware` instance per episode maps the contract onto LangChain:
  `pre_turn` -> `before_model` (stop, notes) and `wrap_model_call` (history view);
  `pre_tool`/`post_tool` -> `wrap_tool_call`; `pre_stop` -> `wrap_tool_call` for the
  submit tool and `after_model` for a reply with no tool call.
- **Budgets are checked in the middleware before any hook runs** and come from runtime
  config; a spec may only tighten them (FR-8).
- **Fail open.** A hook that raises, times out or returns something outside the
  contract is skipped and recorded as a hook error. Runtime budgets still bound the
  episode, and the gate rejects candidates that add hook errors.
- The episode ends when the submit tool accepts a resolution (checked at the next
  `before_model`), not via `return_direct`, because a held or blocked submit call must
  let the loop continue.
- Each case runs synchronously (`agent.invoke`) in a worker thread; concurrency is an
  asyncio semaphore around threads. This avoids needing async twins of every hook.

## Consequences
- A second use case reuses the contract, adapter and runtime unchanged.
- Per-module memory lasts one episode (one sandbox process per episode). There is no
  cross-case memory in v1, which makes NFR-7 trivially true (ADR-0014).
