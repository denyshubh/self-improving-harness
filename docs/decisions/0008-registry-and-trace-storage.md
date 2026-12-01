# 0008: Content-addressed harnesses, event-sourced registry, hash chains

**Status:** Accepted, 2026-11-30

## Decision
- **A harness version ID is the hash of its content** (`harness.json` plus the four
  module files, including the parent ID). A version cannot be edited in place; a
  tampered directory fails to load (FR-7). The spec is JSON so it is canonical and
  needs no TOML writer.
- **A child may not gain privilege** (NFR-4): same module layout, budgets and import
  allow-list no wider than the parent's. Tools belong to the task pack, so a harness
  cannot add any.
- **The registry is an append-only event log.** Status, scores, approver and the
  default pointer are derived by replaying events. Every promotion, rejection and
  rollback therefore carries who decided, when and on what evidence (NFR-14), and
  the governance export is the log itself.
- **Trace store and registry rows are hash-chained** (each row hashes the previous
  hash plus its content) and guarded by `UPDATE`/`DELETE` triggers. `recon verify-chain`
  recomputes both chains. Tail truncation is the one thing a chain cannot see on its
  own, so each run records the chain heads at start and finish.
- **SQLite files per zone**: `var/data`, `var/verifier`, `var/controlplane`,
  `var/evolve` (LangGraph checkpoints), `var/harnesses`. Parquet export via pyarrow.
- **Rollouts are cached** by (version, case, seed, model, dataset hash, prompt
  addendum). A crashed or capped batch resumes without repeating paid work.

## Consequences
- AWS mapping is direct: S3 Object Lock for traces, DynamoDB for registry events.
- Derived views are rebuilt per read; fine at v1 scale, cache them if the log grows.
