# 0005: Verifier semantics and label-safe failure reasons

**Status:** Accepted, 2026-11-30

## Context
FR-9 to FR-11 define scoring but leave several terms open: what "matched totals plus
adjustment equal the observed variance" means, how two exception types in one case
(the OOD split) fit a single `category`, and how the force-match rate is computed.

## Decision
- **Variance** is `actual - expected` in the case currency, for one of two
  comparisons: ledger vs settlement, or settlement vs bank.
- **A resolution lists the records that explain the variance** (`matched`) and the part
  explained by a computed amount (`adjustment_minor`: fees, FX difference). The
  equation invariant is `sum(effect of each matched record) + adjustment == variance`,
  where a record's effect depends only on its own attributes (`rules.py`), not on
  the claimed category.
- **`categories` is a list of one or two types.** In-distribution cases have exactly
  one, satisfying FR-2 literally; compound OOD cases have two. Category sets are
  compared as sets. `["unexplained_variance"]` alone is an escalation, and must match
  nothing and adjust nothing.
- **Pass** only if category set, matched ID sets and adjustment all equal ground
  truth. Reason codes, in precedence order: `no_submission`, `budget_exceeded`,
  `invalid_submission`, `invariant_violation` (unknown, duplicate or foreign IDs),
  `wrongful_force_match`, `wrongful_escalation`, `wrong_category`, `missing_id`,
  `extra_id`, `amount_off`, `wrong_currency`.
- **Details are label-safe**: counts and differences ("ledger: 1 missing, 0 extra",
  "adjustment off by 125 minor units"), never the expected IDs or categories.
- **Force-match rate** = cases where a match was proposed for an escalate-labelled
  case, divided by all cases in the split.
- "No record matched twice across a run" is checked per seed over a whole batch and
  reported with the batch; within one resolution a repeated ID fails the case.

## Consequences
- The verifier is a pure function plus a thin stdio service: no model, no judgement.
- With 40 validation cases one force-match is 2.5%, above the 1% target; the target
  is only measurable on the 100-case test split or larger. Noted for phase 1.
