# 0006: Synthetic data design and requirement interpretations

**Status:** Accepted, 2026-11-30

## Decision
- **One case = one merchant-day.** Each case gets a four-day window of ordinary
  activity (ledger, one settlement batch per day, deposits) and one injected,
  labelled exception. Ground truth is recorded at injection and asserted against the
  equation invariant before it is written.
- **Splits use disjoint merchants**, sizes 60/40/100/60, about 10% escalate cases.
  Split membership is recorded as a SHA-256 over sorted case IDs in the manifest.
- **"Single-currency merchants" (dev) vs FX exceptions.** Read as: the merchant trades
  in one currency. An FX case arises when that merchant is funded in another
  currency. Multi-currency merchants (several trading currencies) appear only in OOD.
- **OOD** = multi-currency merchants, compound cases (two types), high-volume days.
- **Fee model**: `round_half_up(gross * bps / 10000) + fixed * line_count` per batch.
  Fee netting is valid only if the batch fee equals that formula exactly.
- **Escalate decoys** look explainable and are not: a fee that differs from the
  schedule, a late capture that never settles, a chargeback whose amount differs from
  its capture, an FX difference outside tolerance, a line settled for less.
- **No card data at all** (NFR-5). No PAN is generated; every identifier is at most
  six digits, so no 13-19 digit run can exist. A test scans every cell.
- **A reference solver** (`solver.py`), written independently of the generator,
  resolves every case from public data alone. A test requires 100% agreement with
  the labels, which proves each case has one derivable answer. Ambiguous draws
  (for example two deposit subsets with the same sum) are regenerated.

## Consequences
- Difficulty knobs (`captures_per_day`, page size, decoy share) exist for phase-1
  calibration. The seed has **not** been calibrated to the 20-40% dev target: that
  needs a paid baseline run. A three-case live check passed 3 of 3, which suggests
  the generator may be too easy as it stands.
- Record layouts and fee rules are generic acquiring patterns, to be reviewed by a
  reconciliation SME (open question in the requirement).
