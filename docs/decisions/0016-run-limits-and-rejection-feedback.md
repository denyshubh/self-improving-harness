# 0016: Run limits fixed at start, rejection feedback, and aborted episodes

**Status:** Accepted, 2026-12-01. Amends ADR-0010.

## Context
Three things surfaced in the first live evolution rounds.

1. A run was started with a one-round, one-seed limit set through environment
   variables. The approval that resumed it ran under the default configuration
   (8 rounds, 3 seeds), so the run continued into a second round and spent about
   8M tokens nobody intended. Limits read from the live configuration on every node
   meant whoever resumed a run could silently widen it.
2. The first candidate was rejected by the gate for raising the force-match rate.
   A second round would have diagnosed the same failures and had no way to know
   what had already been tried or why it was refused.

3. Stopping that run with Ctrl-C left nine dev rollouts in the trace store with zero
   turns, zero tokens and stop reason `ended`, scored as `no_submission`. They were
   episodes torn down before any model call. The next round diagnosed them as a
   harness fault and proposed a patch (`h77a88b697c985520`) for a problem that does
   not exist.

## Decision
- **An episode that ends before any model call is never scored or stored.** The runner
  raises `EpisodeAborted` and the batch reports as incomplete, like an API outage.
  `recon run --no-cache` re-runs cases so a fresh result supersedes a bad cached one
  (the trace store is append-only; the latest row per case and seed wins).
- **Limits are part of the run.** `max_rounds`, `n_seeds` and `search_token_budget`
  are written into the checkpointed state and the run's `started` event when the
  run starts. Every resume, including the one triggered by an approval, uses those
  saved values. Runs created before this change fall back to the current
  configuration.
- **A run with no saved limits may only finish the round it is in.** The first version
  of this fix let such runs fall back to the current configuration. That was wrong:
  rejecting a candidate on a pre-fix run resumed it under 8 rounds and 3 seeds and it
  ran a further full round, about 43M tokens. A legacy run now stops at the next
  round boundary whatever the configuration says.
- **A run can be closed.** `recon evolve close RUN` records a `close_requested` event.
  A closed run still applies a pending approval decision, then ends without starting
  another round.
- **The proposer is told about earlier rejections.** Its brief lists up to three
  gate-rejected children of the same parent: the module, the diff, and the gate
  checks that failed with their detail lines. These are aggregate results only. No
  validation trajectory, case ID or per-case outcome is passed, so validation is
  still used to gate and not to tune against.
- **A patch identical to one already decided is skipped** before any rollout is
  spent (content-addressed version IDs make the comparison exact).

## Consequences
- Extending a run now takes a deliberate new run, not a resume.
- With rejection feedback, the second live round dropped the "submit now" note the
  first patch had added and passed the gate (ADR-0015 has the baseline; results are
  in the registry under run `run-a9430cc637`).
- Aggregate gate feedback is a weak channel from validation to the optimizer. Over
  many rounds it could still leak signal; the test splits remain untouched as the
  final check.
