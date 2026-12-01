# 0011: Definitions of the comparison baselines

**Status:** Accepted, 2026-11-30

## Decision
- **Seed**: the frozen seed harness.
- **Best-of-N**: N independent seed-harness rollouts per case, majority vote on
  (categories, matched IDs, adjustment), ties to the earliest. Voting uses no labels.
  N is chosen so compute per case matches the evolved harness with search cost spread
  over 500 production cases, capped by `best_of_n_max`. Tokens charged are the sum of
  all N rollouts.
- **Prompt-only reflection**: up to three rounds; the optimizer rewrites guidance
  appended to the system prompt from condensed dev failures; kept only if validation
  improves. Harness code never changes.
- **Ungated full rewrite**: the optimizer rewrites each of the four modules in turn
  with no diff budget, no blocklist and no promotion gate. Only the safety checks
  needed to load the code remain. Registered in the registry, never promoted.
- All methods are scored on the same test splits and seeds, on the primary model and
  zero-shot on the transfer model, and appear in one report with mean and spread.
- **Payback** = search tokens / (seed tokens per solved case - evolved tokens per
  solved case), reported as "not reached" when there is no saving.
- **Ablation**: each accepted patch is reverted on its own; skipped when a later patch
  changed the same module, since reverting it alone is not well defined.
