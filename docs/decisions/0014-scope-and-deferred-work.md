# 0014: What v1 leaves out, and why

**Status:** Accepted, 2026-11-30

| Item | Requirement | State | Reason |
| --- | --- | --- | --- |
| Merge step for conflicting patches | FR-24 (Should) | Not built | One module per round on a single lineage produces no concurrent patches to merge. Needed only once rounds run in parallel. |
| Cross-case memory and generated rules | NFR-7 | Not applicable | Module memory lasts one episode. Nothing persists, so there is nothing to re-validate. Adding persistence must add provenance and re-validation with it. |
| Branch-coverage threshold for model-written modules | NFR-15 | Partly | Seed modules are unit-tested directly. Candidates must pass the sandboxed contract suite and the changed-lines-executed gate; a numeric coverage floor for candidates is not enforced. |
| OS-level sandbox | NFR-3 | Partly | Python-level layers only (ADR-0004). |
| Seed calibration to 20-40% on dev | Phase 1 gate | Done, one seed | Seed scores 35% on dev with Sonnet 5.5 (ADR-0015). Three-seed confirmation not run. |
| Full live experiment | Acceptance | Not run | Same. Verified live: three dev cases on the seed harness. |
| Live run of diagnoser and proposer | FR-10, FR-11 | Not run | Covered by tests with scripted models. |
| AWS deployment | Non-goal | Designed only | Per the requirement. |
| Git repository and CI execution | Version rule 2 | Workflow file only | The folder is not a git repository; `.github/workflows/ci.yml` is ready for when it is. |
| p95 latency under 60 s | NFR-9 | Measured, not enforced | Recorded per rollout and reported in stats. |
