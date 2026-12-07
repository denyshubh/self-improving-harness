# Decision log

Every decision that shaped the build, one record each. A record states the context, the
decision, and what follows from it. Add a new numbered file for a new decision; never
rewrite an accepted one, supersede it.

| # | Decision | Status |
| --- | --- | --- |
| [0001](0001-toolchain-and-version-policy.md) | uv workspace, Python 3.15.2, exact pins everywhere | Accepted |
| [0002](0002-trust-zones.md) | Three trust zones mapped to processes and capabilities | Accepted |
| [0003](0003-hook-contract-and-langchain-adapter.md) | Neutral four-hook contract compiled to one LangChain middleware | Accepted |
| [0004](0004-sandbox-for-harness-modules.md) | Harness modules run in a locked-down subprocess | Accepted |
| [0005](0005-verifier-and-resolution-semantics.md) | Verifier semantics and label-safe failure reasons | Accepted |
| [0006](0006-synthetic-data.md) | Synthetic data design and requirement interpretations | Accepted |
| [0007](0007-claude-model-usage.md) | How Claude models are called | Accepted |
| [0008](0008-registry-and-trace-storage.md) | Content-addressed harnesses, event-sourced registry, hash chains | Accepted |
| [0009](0009-promotion-gate.md) | Exact definition of each promotion-gate check | Accepted |
| [0010](0010-evolution-orchestration.md) | LangGraph orchestration, approval and resume | Accepted |
| [0011](0011-baselines.md) | Definitions of the comparison baselines | Accepted |
| [0012](0012-offline-simulation.md) | Deterministic test doubles for offline runs | Accepted |
| [0013](0013-console.md) | Console scope and authentication | Accepted |
| [0014](0014-scope-and-deferred-work.md) | What v1 leaves out, and why | Accepted |
| [0015](0015-difficulty-calibration.md) | Difficulty calibration: seed at 35% on dev | Accepted |
| [0016](0016-run-limits-and-rejection-feedback.md) | Run limits fixed at start; proposer sees earlier gate rejections | Accepted |
| [0017](0017-paper-alignment-and-multi-use-case.md) | Seed-relative token budget, two-stage gate, trace search, task-pack extension points | Accepted |
| [0018](0018-opentelemetry.md) | OpenTelemetry GenAI conventions, metrics and OTLP export | Accepted |
| [0019](0019-live-3d-view.md) | Live view that tells a run as a five-scene story; OTLP receiver in the console | Accepted |
