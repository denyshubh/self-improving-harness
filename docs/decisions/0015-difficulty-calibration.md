# 0015: Difficulty calibration of the synthetic data

**Status:** Accepted, 2026-12-01. Supersedes the calibration note in ADR-0006.

## Context
The phase-1 gate requires the seed harness to score 20-40% on dev, so there is room
to show improvement. The first dataset (generator version 1) was far too easy:

| Dataset | Model | Dev pass rate (1 seed) | Turns (median / max) | Tokens per case |
| --- | --- | --- | --- | --- |
| v1 | claude-sonnet-5-5 | 59 / 60 (98.3%) | 4 / 5 | 22,800 |
| v1 | claude-haiku-5-5 | 56 / 60 (93.3%) | 5 / 8 | 36,300 |

The seed's 12-turn limit never bound, because the model fetched pages in parallel
and every case finished in a handful of turns.

## Decision
Generator version 2 makes cases long-horizon rather than trickier. The aim is failures
a better harness can fix, not failures of reasoning.

1. **Sequential paging.** Lookups return an opaque `next_cursor` instead of page
   numbers. A cursor is valid only for the query that issued it and cannot be guessed,
   so pages of one list cannot be fetched in parallel. Page size is 5.
2. **Per-line fees.** The fee schedule charges each settled line a rounded percentage
   plus a fixed fee. Rounding per line means the batch gross cannot give the fee, so a
   fee case needs every batch line.
3. **Bank-account noise.** Each value date carries 60-90 unrelated lines
   (`other_credit` / `other_debit`). Only `deposit` and `chargeback_debit` lines count.
   Bank-line IDs are assigned in shuffled order and batch lines are shuffled, so
   neither page position nor ID order reveals the relevant records.
4. **Volume mix.** 90% of cases are heavy (65-100 captures on the case day), 10% light
   (10-25 captures, 3-8 noise lines). OOD high-volume days have 100-125 captures.
5. The ledger tool lost its `entry_type` filter; refunds must be found by reading.
6. Calculator limits were raised (8,000 characters) for long per-line sums.

Every case still has exactly one answer derivable from public data: the independent
reference solver agrees with all 260 labels on the new data (a test enforces it).
Tests pin their own small dataset (`TEST_GENERATOR`), so they do not move when
production difficulty is recalibrated.

## Measurements (seed harness, claude-sonnet-5-5, dev, 1 seed)

| Step | Change | Pass rate | Failures |
| --- | --- | --- | --- |
| Sample of 16 | Cursors, page size 5, 30-60 captures, light noise | 15 / 16 | 1 turn limit |
| Sample of 16 | + per-line fees, heavy noise, 30% light | 10 / 16 | 6 turn limit |
| Sample of 16 | + shuffled bank IDs and batch lines | 9 / 16 | 7 turn limit |
| Full dev | Heavy 65-100 captures, 30% light | 30 / 60 (50%) | 29 turn limit, 1 extra ID |
| **Full dev** | **10% light (final)** | **21 / 60 (35%)** | **39 turn limit** |

Final baseline: 86,900 tokens per case, 248,200 per solved case, p95 latency 23.8 s,
no wrongful force-matches. All 21 submissions were correct.

## Consequences
- **The headroom is one failure mode.** Every failure is the seed's control module
  stopping a case that was still making progress. Raising the turn limit should
  recover much of it in a single patch. What comes after is untested: with raw
  history, longer episodes grow token use roughly quadratically, which is where the
  context module should matter.
- **Cost rose sharply.** One dev pass costs about 5.2M tokens on the seed, and cases
  that run past 12 turns will cost more. A candidate validation (40 cases x 3 seeds)
  is on the order of tens of millions of tokens; the full experiment is likely
  several hundred million. Check `runner.max_tokens_per_batch` and
  `evolution.search_token_budget` before starting one.
- `gate.max_mean_tokens_per_case` was raised from 80,000 to 300,000 as a placeholder.
  It must be set from a measured baseline once a longer-running harness exists.
- The 35% figure is one seed. The spec requires three seeds with spread for any
  reported score.
- Haiku 5.5 has not been run on the v2 data.
- Earlier runtime state is archived, git-ignored, as `var-baseline-v1` (the v1
  baselines above) and `var-hard-v2a` to `var-hard-v2d` (calibration steps).
