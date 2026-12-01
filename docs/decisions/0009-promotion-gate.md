# 0009: Exact definition of each promotion-gate check

**Status:** Accepted, 2026-11-30

## Decision
The gate is a pure function over validation statistics only. A candidate passes when
all of these hold:

1. **Changed lines executed.** At least one line the patch added or changed ran in a
   validation rollout. `def`/`class` header lines are excluded, since they run at
   import whether or not the body is ever called. A pure deletion is anchored to the
   nearest surviving executable line. A patch that changes no executable line fails.
2. **Validation not regressed.** Mean pass rate over seeds >= parent's, plus an
   optional `min_improvement` margin (default 0).
3. **Force-match rate not increased** versus the parent.
4. **Mean tokens per case within the absolute budget** (`gate.max_mean_tokens_per_case`).
5. **No more hook errors than the parent** (added beyond the requirement: a patch
   that crashes must not ship just because the runtime fails open).
6. **Same evaluation size** as the parent (cases and seeds), so rates are comparable.

A passing candidate still needs a human decision before it becomes the default (FR-23).

## Consequences
- A changed module-level constant counts as executed once the module loads; that is
  weak evidence, and check 2 carries the weight for such patches.
- With 40 validation cases one case is 2.5 points. Three seeds are averaged, and
  `min_improvement` exists for when variance proves high.
