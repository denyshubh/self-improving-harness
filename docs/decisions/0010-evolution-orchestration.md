# 0010: LangGraph orchestration, approval and resume

**Status:** Accepted, 2026-11-30

## Decision
- **Graph**: `evaluate -> diagnose -> propose -> validate -> approve -> deploy ->
  next_round`, with a SQLite checkpointer. Every node boundary is a checkpoint; a
  crashed run resumes at its node and paid rollouts return from the cache (FR-22).
- **Data discipline**: dev rollouts feed only the diagnoser, validation rollouts feed
  only the gate, test splits are untouched during evolution (a test asserts it).
- **Diagnoser**: clustering by verifier reason is deterministic code. Labelling
  (harness fault vs model limit, suspect module) is done by the optimizer model
  through a tool call; when the model gives no usable label the rules label the
  cluster and record `labelled_by: heuristic-fallback`. `diagnoser = "heuristic"`
  runs rules only.
- **Proposer**: one module per round; diff budget 60 lines shrinking 20% a round to a
  floor of 15; blocklist; static checks; contract suite in the sandbox; up to
  `proposer_attempts` tries with check feedback, all before any rollout spend.
- **Scheduler** (FR-26): Thompson sampling over failure signatures, weighted by share
  of failures; a signature that failed twice is dropped. `largest` is the alternative.
- **Approval** is a LangGraph interrupt. **The registry is the authority**: the graph
  continues only once a decision event exists, whatever a resume call says.
  `recon evolve resume` on an undecided run keeps waiting.
- **Auto-approval** exists only for experiments, must name a person
  (`--approver`), and is recorded as `auto:<name>`, never as a plain human approval.
- **Stop conditions**: max rounds, search token budget, no harness-fault cluster, or
  a hard token cap (clean stop, resumable).

## Consequences
- Search tokens (rollouts during evolution plus optimizer calls) are tracked
  separately from per-case runtime tokens (NFR-8).
