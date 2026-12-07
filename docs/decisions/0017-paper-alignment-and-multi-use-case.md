# 0017: Paper alignment and readiness for many use cases

**Status:** Accepted, 2026-12-03. Amends ADR-0009 (gate), ADR-0010 (orchestration) and
ADR-0011 (baselines).

## Context
A review against the paper ("Harnesses That Improve Themselves", arXiv 2611.22299v1)
found the structure in place but several of its checks missing or weakened. The harness
will also serve many enterprise use cases, so nothing use-case specific may stay
hard-coded in the generic loop.

1. **The token cap did not bind.** The paper's B_tok (110k) sat *below* its seed's mean
   (114.8k), which is why it rejected "raise the turn limit" and pushed the loop to
   compaction. Our gate budget was a 300k placeholder against a measured 86.9k seed.
   With every live failure a turn-limit stop (ADR-0015), the likely first promotion was
   exactly the edit the paper rejected.
2. **The gate ignored dev.** The paper requires non-regression on both the evolution
   and validation splits, and execution checked on the targeted failure cluster.
3. **The diagnoser saw too little.** Two condensed examples per cluster, tool results
   reduced to a character count, and only the model's last 300 characters. The paper's
   attribution rule needs the model's reasoning, and it reports that optimizers without
   searchable raw trajectories stall.
4. **One-off failures could drive a patch.** The paper ties every patch to a recurring
   cluster.
5. **The ungated baseline was not the paper's.** It made four sequential single-module
   edits from one cluster; the paper rewrites all files at once.
6. **Split names and metrics were recon-specific** inside the generic loop and report.

## Decision
- **Seed-relative token budget (B_tok).** `gate.max_tokens_ratio_to_seed` (default 1.0):
  a candidate's mean tokens per validation case may not exceed this multiple of the
  lineage's *seed* harness, measured once per run and saved in the run state. The
  effective budget is the lower of that and `gate.max_mean_tokens_per_case`. Anchoring
  to the seed, not the parent, stops cost creeping up across runs. The basis is stored
  with every gate decision. A per-case runtime cap (FR-8) still applies separately.
- **Two-stage gate.** Stage one runs the candidate on validation (ADR-0009 checks).
  Only if all pass does stage two run it on dev and add `dev_not_regressed` and
  `changed_lines_executed_on_target` (changed lines ran on a dev case of the cluster the
  patch targets). `gate.check_dev` turns stage two off. A rejected candidate never
  spends dev rollouts.
- **Recurring clusters only.** `evolution.min_cluster_cases` (default 2) distinct dev
  cases before a cluster is eligible. A round whose harness faults are all one-offs ends
  with `no_recurring_harness_fault_cluster`.
- **Attribution signals and full trajectories.** Clusters record every member case and
  `solved_elsewhere` (cases that pass on another seed or version: the paper's "solved on
  retry"). Condensed steps now include the model's text and a tool-result excerpt. The
  diagnoser and proposer get read-only `list_runs`, `read_run`, `search_runs` and
  `harness_history` tools over a fixed set of *dev* rollouts (the parent's, plus passing
  runs of the same cases under earlier versions). The explorer holds records, not a
  trace-store handle, so validation, test, labels and the verifier stay out of reach.
  The diagnoser prompt states the paper's rule (reasoning right or solved on retry but
  tooling, context or stopping failed: harness fault; clean tools and intact context but
  wrong reasoning: model limit, no patch). The proposer is told to prefer deterministic
  code over messages to the model and that cost per case is gated.
- **Paper-faithful rewrite baseline.** One optimizer session with a `write_file` tool
  over all four modules, no diff budget, blocklist or gate. Runtime caps still bind.
- **Task-pack extension points** (optional, looked up with `getattr`):
  `split_roles` (dev, validation, test splits, primary test), `split_titles`,
  `seed_dir`, `process_flags(case, submission, events)` and `guarded_flags`. Split roles
  are checked against the pack's splits before anything is spent. Process flags are
  stored on every rollout, reported as rates, and those named in `guarded_flags` become
  gate checks. Recon reports `unverified_submission` (a resolution submitted with no
  successful `calculate` call, the domain's "unverified exit") and guards nothing, since
  resolving more cases can raise the rate without being a regression.
- **Ablations** run on every test split.

## Consequences
- With the 1.0 default, a patch that buys accuracy with more tokens per case is refused.
  The simulated test double shows this: its verify patch (+29 points on validation,
  +5% tokens) is rejected, so tests set 1.5. Live runs should start at 1.0 and loosen
  only by a recorded decision.
- Measuring the seed on validation is cached in the trace store, so the budget usually
  costs nothing beyond round 0's evaluation.
- Dev now feeds the gate as well as the diagnoser. Test splits are still untouched
  during evolution.
- Not built, still deferred (ADR-0014): the merge pass for concurrent patches, archives
  for branching search, a task router, and a numeric coverage floor for model-written
  modules.
