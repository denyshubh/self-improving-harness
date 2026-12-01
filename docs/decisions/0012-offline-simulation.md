# 0012: Deterministic test doubles for offline runs

**Status:** Accepted, 2026-11-30

## Context
CI cannot call a paid API, and the loop has too many moving parts to trust without
running it end to end.

## Decision
`models.provider = "simulated"` swaps in two deterministic chat models that go through
the same agents, tools, sandbox, verifier and gate as the real ones:

- **Simulated analyst**: replays the lookups the reference solver needed, one tool
  call per turn, then submits. It has three seeded quirks: long cases outrun a short
  turn limit, it sometimes answers in prose instead of submitting (and complies when
  told to), and it sometimes submits a wrong answer.
- **Simulated optimizer**: two canned repairs (raise the control turn limit; make the
  verify module send the agent back when it stops without submitting).

## Consequences
- The whole system runs in about a minute with no key, including the approval
  interrupt, resume, rollback and the full experiment report.
- **Simulated numbers are not evidence about Claude.** Reports from simulated runs
  carry a banner saying so, and model names are prefixed `simulated:` so their
  rollouts can never be confused with or cached as real ones.
