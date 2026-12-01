# Self-Improving Reconciliation Agent — Features & Requirements

Nov 30, 2026 · @Shubham

## Summary

We will build **Recon Agent**, a LangChain agent on Claude that resolves merchant settlement reconciliation exceptions. Around it sits a self-improvement loop that evolves the agent's harness code, not its prompts or weights, and promotes a change only when it passes a deterministic, read-only verifier.

This use case fits the paper's method because every exception has a provably correct answer. The matched records and the adjustment amount, to the cent, can be checked by code with no LLM judge. That gives the loop a trustworthy reward R(τ), the one ingredient the template cannot work without.

**v1 scope:** one use case, run end to end locally with `uv`, on synthetic data. It covers the task agent, the four harness modules, the outer loop (diagnose → propose → validate → deploy), the verifier, a harness registry, and a small operator console. AWS deployment is designed but comes after v1.

## Business context and problem

Every day a merchant acquirer reconciles three record sets per merchant. Each mismatch between them becomes an exception that a person investigates by hand.

| Record set | What it says | Typical source |
| --- | --- | --- |
| Transaction ledger | What the merchant sold (auths, captures, refunds) | Gateway / POS ledger |
| Settlement / clearing batch | What the networks cleared, net of interchange and scheme fees | Processor settlement files |
| Funding / bank deposit | What actually landed in the merchant's account | Bank statement lines |

**Exception types in scope for v1** (each has a deterministic correct resolution):

1. Fee netting: settlement lower than captures by the interchange and scheme fees from the fee schedule.
2. Timing / cut-off: a capture after cut-off settles in the next batch (a T+1 or T+2 match).
3. Split or batched deposits: one deposit covers several settlement batches, or one batch is paid in several deposits.
4. Refunds and reversals netted in the same batch.
5. Chargeback debits deducted from funding.
6. FX conversion differences on cross-currency settlement, within the rate table's tolerance.
7. Duplicates: the same capture posted twice in the ledger.
8. Genuine unexplained variance: no rule explains the gap, so the case is escalated to a person, not force-matched.

**The problem:** resolving each type needs several lookups, arithmetic to the cent, and judgement on which rule applies. Hand-written agent harnesses for this kind of work typically show the failure modes the paper names: they stop with no proposal, lose earlier lookups when context grows, loop on the same query, or force a match to avoid escalating.

**Assumption to confirm:** record layouts, fee rules and exception types above are generic acquiring patterns, not Global Payments' internal formats. v1 uses only synthetic data shaped like them.

## Goals, non-goals and success metrics

**Goals**

1. Prove a harness can improve itself on a real enterprise workflow, measured by a deterministic verifier.
2. Ship a reusable template: four-module harness contract, outer loop, verifier interface, registry. A second use case should need only a new task pack.
3. Show the paper's two economic claims on our data: fewer tokens per solved case, and gains that carry to another Claude model without retuning.

**Non-goals for v1**

- No real merchant, cardholder or bank data. No PCI-scoped systems.
- No fine-tuning or weight updates.
- No autonomous posting to a real ledger. The agent proposes resolutions, and people or downstream systems act on them.
- No AWS deployment (designed in the architecture section, built after v1).
- No other agent frameworks. LangChain only, with LangGraph where state and checkpoints are needed.

**Success metrics** (measured on the held-out test split, against the frozen seed harness)

| Metric | Target | How measured |
| --- | --- | --- |
| Resolution accuracy | Seed + 25 points or more | Verifier pass rate, exact match to the cent |
| Wrongful force-match rate | ≤ 1% | Proposals that match a case labelled "escalate" |
| Tokens per solved case | ≥ 50% below seed | Token totals from the trace store |
| Out-of-distribution accuracy | Within 10 points of in-distribution | Held-out exception mix and new merchant profiles |
| Cross-model transfer | Evolved harness beats seed on a second Claude model | Zero-shot run, no retuning |
| Search payback | Search tokens repaid within 500 production cases | Search cost ÷ tokens saved per case |
| Regression on promotion | 0 | No promoted harness below its parent on validation |

Targets are starting hypotheses taken from the paper's results. Phase 1 recalibrates them after measuring the seed baseline.

## Users and personas

| Persona | What they need from the system | Main surface |
| --- | --- | --- |
| Reconciliation analyst | A proposed resolution per exception, with evidence and a confidence flag, and clear escalations for anything unexplained | Case view in the console |
| Reconciliation ops lead | Queue throughput, accuracy trend, escalation rate, cost per case | Console dashboard |
| AI platform engineer (owner) | Run and inspect evolution rounds, approve or reject promotions, roll back a harness | Console: runs, registry, diffs |
| Risk / model governance | An audit trail of every harness version: its diff, scores, approver and lineage. Proof the verifier and logs are tamper-proof | Registry export, audit log |
| Template adopter (another team) | Add a new use case by writing a task pack (tools, data, verifier) without touching the loop | Task-pack interface and docs |

## Features

The system has five feature areas. Areas A and B form the runtime that does the work. C and D form the machinery that improves it, and they are never editable by the optimizer. E is the operator surface.

| ID | Feature | Area | What it delivers |
| --- | --- | --- | --- |
| F1 | Recon task agent | A. Task agent | A LangChain `create_agent` agent on Claude that takes one exception and returns a structured resolution: category, matched record IDs, adjustment amount, evidence, or an escalation |
| F2 | Recon tool pack | A. Task agent | Read-only tools: ledger lookup, settlement batch lookup, bank line lookup, fee schedule, FX rate table, merchant profile. Plus one `submit_resolution` tool with a strict schema |
| F3 | Four-module harness | B. Harness | Context, Control, Action and Verify modules. Each is a separate file implementing the neutral hook contract, compiled to LangChain middleware |
| F4 | Seed harness | B. Harness | A deliberately minimal starting point (raw history, fixed turn limit, raw tool output, pass-through stop) so improvements are measurable |
| F5 | Harness spec and loader | B. Harness | A versioned spec naming the module files, budgets and the optimizer's write scope. The runtime loads any registered version by ID |
| F6 | Deterministic verifier | C. Control plane | Scores a resolution against ground truth and checks invariants. Read-only, run outside the agent's process |
| F7 | Promotion gate | C. Control plane | Accepts a candidate only if its changed lines executed, validation does not regress, and token use stays within budget |
| F8 | Harness registry | C. Control plane | Every version with its parent, diff, module touched, scores, cost, approver and status |
| F9 | Trace store | C. Control plane | Append-only store of every rollout trajectory, tool call, token count and verifier result |
| F10 | Diagnoser | D. Evolution loop | Clusters failures by verifier error, diffs passing and failing runs, and labels each cluster "harness fault" or "model limit" |
| F11 | Proposer | D. Evolution loop | A LangChain agent on Claude that edits exactly one module per step, within a diff budget, using constrained file tools |
| F12 | Evolution orchestrator | D. Evolution loop | A LangGraph graph running diagnose → propose → validate → deploy, with checkpoints, resume, and a human approval interrupt |
| F13 | Rollout runner | D. Evolution loop | Parallel, rate-limited execution of a harness version over a task split, with cost caps |
| F14 | Baselines | D. Evolution loop | Seed, Best-of-N at the same compute, prompt-only reflection, and an ungated full rewrite, for honest comparison |
| F15 | Cross-model evaluation | D. Evolution loop | Re-runs any frozen harness on a second Claude model to measure transfer |
| F16 | Operator console | E. Console | Case view, run history, harness diffs, metric trends, approve / reject / roll back |
| F17 | Synthetic data generator | E. Tooling | Generates merchants, ledgers, settlements and deposits with injected, labelled exceptions and fixed splits |

## Functional requirements

Must = required for v1 acceptance. Should = in v1 if time allows. Each requirement traces to a feature.

### Task agent and harness

| ID | Requirement | Priority | Feature |
| --- | --- | --- | --- |
| FR-1 | The agent accepts one exception case (ID, merchant, date, observed variance) and returns exactly one resolution, or an escalation, through `submit_resolution` | Must | F1 |
| FR-2 | A resolution holds: category (one of the 8 types), matched record IDs per record set, adjustment amount in minor units with currency, an evidence list citing tool results, and a confidence level | Must | F1 |
| FR-3 | All amounts are integers in minor units. The agent never does money arithmetic in free text: a `calculate` tool does exact decimal arithmetic | Must | F2 |
| FR-4 | All lookup tools are read-only and return paged, size-capped results. No tool can write to the data store | Must | F2 |
| FR-5 | The harness is exactly four modules (Context, Control, Action, Verify). Each implements only the hooks pre\_turn, pre\_tool, post\_tool and pre\_stop, compiled to LangChain middleware | Must | F3 |
| FR-6 | The seed harness keeps full raw history, a fixed 12-turn limit, raw tool output, and a pass-through stop hook | Must | F4 |
| FR-7 | Any registered harness version can be loaded and run by its ID with no code changes outside its module files | Must | F5 |
| FR-8 | Per-case budgets (max turns, max tokens) are enforced by the runtime, not by the harness modules, so the optimizer cannot raise them | Must | F5 |

### Control plane

| ID | Requirement | Priority | Feature |
| --- | --- | --- | --- |
| FR-9 | The verifier scores each case 1 only if the category, the set of matched IDs and the adjustment amount (to the minor unit) all equal ground truth. For "escalate" cases it scores 1 only for an escalation | Must | F6 |
| FR-10 | The verifier also checks invariants: no record matched twice across a run, every matched ID exists, and matched totals plus adjustment equal the observed variance | Must | F6 |
| FR-11 | The verifier returns a machine-readable failure reason per case (wrong category, missing ID, amount off by N, no submission, budget exceeded) | Must | F6, F10 |
| FR-12 | The gate promotes a candidate only if: its changed lines executed in at least one validation rollout, the validation pass rate is not below the parent's, the wrongful force-match rate is not above the parent's, and mean tokens per case are within budget | Must | F7 |
| FR-13 | The registry stores per version: ID, parent ID, module touched, unified diff, diagnosis that motivated it, dev / validation / test scores, tokens, status (candidate, rejected, promoted, rolled back) and approver | Must | F8 |
| FR-14 | Every rollout writes its full trajectory, token counts and verifier result to the append-only trace store, keyed by harness version and case ID | Must | F9 |

### Evolution loop

| ID | Requirement | Priority | Feature |
| --- | --- | --- | --- |
| FR-15 | The diagnoser groups failed dev-split rollouts by verifier reason and produces at most 5 clusters per round, each with example case IDs and a share of failures | Must | F10 |
| FR-16 | For each cluster, the diagnoser labels it "harness fault" (the reasoning was right but tooling, context or stopping failed) or "model limit". Only harness-fault clusters go to the proposer. A round with none ends the loop | Must | F10 |
| FR-17 | The diagnoser compares passing and failing trajectories of the same case (across retries or versions) when both exist | Should | F10 |
| FR-18 | The proposer may write only inside one module file per step, through file tools scoped to that path. Writes elsewhere are rejected by the tool, not by instruction | Must | F11 |
| FR-19 | Each patch is within the round's diff budget (starting at 60 changed lines and shrinking by 20% a round, minimum 15). Over-budget patches are rejected before validation | Must | F11 |
| FR-20 | Patches are rejected if they reference case IDs, merchant IDs, specific amounts from the dev split, or the verifier, as a guard against task-specific hacks | Must | F11 |
| FR-21 | A patch must pass static checks (it compiles, conforms to the contract, imports only from an allow-list) and the module's unit tests before any rollout spend | Must | F11 |
| FR-22 | The orchestrator runs rounds until a stop condition: max rounds, search token budget spent, or no harness-fault cluster. It checkpoints after every stage and resumes after a crash | Must | F12 |
| FR-23 | Promotion to "default" requires human approval in the console. An approval interrupt pauses the graph until a decision | Must | F12, F16 |
| FR-24 | When two accepted patches from different modules conflict, a merge step reconciles them and the merged version passes the gate again | Should | F12 |
| FR-25 | The rollout runner runs N cases in parallel with a configurable concurrency and a hard per-run token cap, and retries API errors with backoff without counting them as agent failures | Must | F13 |
| FR-26 | A bandit scheduler gives more rollouts to clusters whose patches are most likely to succeed | Should | F13 |
| FR-27 | Baselines (seed, Best-of-N with N matched to the evolved harness's compute, prompt-only reflection, ungated full rewrite) run on the same splits and appear in one comparison report | Must | F14 |
| FR-28 | Any frozen harness can be re-run on a second Claude model and its scores reported next to the primary model's | Must | F15 |

### Console and tooling

| ID | Requirement | Priority | Feature |
| --- | --- | --- | --- |
| FR-29 | Case view shows the exception, the proposed resolution, its evidence and the verifier result side by side | Must | F16 |
| FR-30 | Run view lists rounds with clusters, patches, gate results and costs. Any two versions can be diffed | Must | F16 |
| FR-31 | One action rolls back the default harness to any earlier promoted version | Must | F16 |
| FR-32 | Dashboard charts accuracy, force-match rate and tokens per solved case by harness version | Should | F16 |
| FR-33 | The data generator produces a seeded, reproducible dataset with fixed splits: dev, validation, in-distribution test, out-of-distribution test | Must | F17 |

## Non-functional requirements

The most important rule: anything the optimizer can write to, it can eventually game. So the verifier, ground truth, logs, budgets and permissions sit outside everything it can edit.

| ID | Area | Requirement |
| --- | --- | --- |
| NFR-1 | Isolation | The verifier and ground-truth labels run in a separate process with their own storage. The agent and proposer processes have no read access to labels and no write access to the verifier, trace store or registry |
| NFR-2 | Tamper evidence | The trace store and registry are append-only. Each record carries a hash of the previous one so any edit is detectable |
| NFR-3 | Least privilege | Proposer file tools are scoped to one module path per step. Patched code runs in a sandboxed subprocess with no network access except the Anthropic API through the runtime's client |
| NFR-4 | No privilege growth | A child harness cannot add tools, imports outside the allow-list, or permissions its parent did not have |
| NFR-5 | Data | v1 uses synthetic data only. No real PAN, cardholder, merchant or bank data enters prompts, traces or test fixtures. The generator never produces values that pass a Luhn check as card numbers |
| NFR-6 | Secrets | The Anthropic API key loads from the environment or a secrets manager. It never appears in code, traces, logs or the console |
| NFR-7 | Memory hygiene | Any persistent memory or generated rule records its source harness version and is size-capped. It is re-validated when the verifier or policy changes |
| NFR-8 | Cost | Hard caps on tokens per case, per rollout batch and per evolution run. A run stops cleanly when a cap is hit. Search and runtime costs are reported separately |
| NFR-9 | Latency | p95 time to resolve one case under 60 s on the primary model with the promoted harness |
| NFR-10 | Reliability | Rate-limit and 5xx errors from the API are retried with jittered backoff and kept out of agent scores. An evolution run survives a process restart by resuming from its last checkpoint |
| NFR-11 | Reproducibility | Every run records dataset seed, split hashes, harness version, model IDs, sampling settings and the uv lockfile hash. Re-running a frozen version gives scores within the expected sampling variance |
| NFR-12 | Statistical honesty | Each reported score is the mean of at least 3 seeds with its spread. Test splits are scored only for final reports, never used for promotion |
| NFR-13 | Observability | Every model and tool call emits an OpenTelemetry span tagged with harness version, case ID and module, ready to export to LangSmith or CloudWatch later |
| NFR-14 | Audit | Every promotion, rejection and rollback records who or what decided it, when, and on which evidence. The full lineage can be exported for governance review |
| NFR-15 | Code quality | Each harness module has unit tests covering its error and recovery paths with branch coverage of at least 80%. Lint, type checks and tests run in CI on every patch |

## Tech stack and version policy

The build uses the latest stable releases as of 30 Nov 2026, locked with `uv`. LangGraph is used only for the evolution orchestrator, which needs durable state, checkpoints and a human approval interrupt. The task agent and proposer use plain LangChain `create_agent` with middleware.

| Component | Choice | Version floor (latest as of 30 Nov 2026) | Used for |
| --- | --- | --- | --- |
| Python | CPython, pinned in `.python-version` | 3.12 (langchain needs ≥ 3.11) | Everything |
| Package and env manager | `uv` with a workspace, committed `uv.lock` | Latest stable | Install, run, lock, CI |
| Agent framework | [langchain](https://pypi.org/project/langchain/) | 1.5.2 | Task agent, proposer, middleware |
| Model integration | [langchain-anthropic](https://pypi.org/project/langchain-anthropic/) | 1.7.13 | Claude chat models, token usage |
| Orchestration | [langgraph](https://pypi.org/project/langgraph/) + SQLite checkpointer | 1.2.24 | Evolution loop graph, resume, interrupts |
| Task model | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | — | Recon task agent (primary) |
| Transfer model | Claude Haiku 5.5 (`claude-haiku-5-5`) | — | Zero-shot transfer test, cheap baselines |
| Optimizer model | Claude Opus 5.5 (`claude-opus-5-5`) | — | Diagnoser and proposer |
| Storage (v1) | SQLite for registry and traces, Parquet exports | — | Local, single machine |
| Console | FastAPI backend with a light web UI | Latest stable | Operator surface |
| Quality | pytest, coverage, ruff, pyright | Latest stable | CI on every patch |
| Telemetry | OpenTelemetry SDK | Latest stable | Spans for model and tool calls |

**Version rules**

1. At kickoff, run a fresh `uv lock --upgrade` and record resolved versions in the README. The floors above are the minimum.
2. Every dependency, including transitive ones, is pinned through `uv.lock`. CI fails if the lockfile is out of date.
3. Model IDs live in config, never in code. Moving to a new Claude model is a config change followed by a full baseline re-run.
4. Upgrades happen on a schedule, with the seed and promoted harnesses re-scored before and after.

**Repo layout** (uv workspace members): `harness-core` (contract, loader, adapters), `recon-taskpack` (tools, data generator, verifier, splits), `evolve` (diagnoser, proposer, LangGraph orchestrator, runner, baselines), `controlplane` (registry, trace store, gate), `console` (API and UI).

## Data and evaluation

The evaluation set is 260 synthetic exception cases in four fixed splits. Only dev drives proposals, only validation drives promotion, and the two test splits are scored only for final reports.

| Split | Cases | Contents | Used by |
| --- | --- | --- | --- |
| Dev | 60 | All 8 exception types, single-currency merchants | Diagnoser, proposer |
| Validation | 40 | Same distribution as dev, different merchants | Promotion gate |
| Test, in-distribution | 100 | Same distribution, unseen merchants | Final report only |
| Test, out-of-distribution | 60 | Multi-currency merchants, two exception types in one case, higher-volume batches | Final report only |

**Generator requirements**

- A merchant profile (MCC, currencies, fee plan, settlement schedule, volume) drives realistic ledgers, settlement batches and deposits.
- Exceptions are injected by rule, with ground truth recorded at injection: category, matched IDs, adjustment amount.
- About 10% of cases are true "escalate" cases with noise that looks explainable but is not, to test force-matching.
- Generation is seeded and deterministic. Split membership is fixed by hash and stored with the dataset version.

**Verifier contract:** input is a case ID plus the submitted resolution; output is pass/fail, a failure reason code and a detail string. It loads ground truth from storage that only its own process can read.

**Experiment protocol** (mirrors the paper)

1. Baseline: score the seed harness on all splits, 3 seeds, on Sonnet 5.5.
2. Evolve: run modular gated evolution, one module per round, for up to 8 rounds or the search budget, on Sonnet 5.5.
3. Compare: run Best-of-N at the same compute, prompt-only reflection, and an ungated full rewrite on the same splits and budget.
4. Transfer: freeze each method's final harness and re-run it zero-shot on Haiku 5.5.
5. Ablate: remove each accepted module patch one at a time to measure what it contributes.
6. Report: accuracy, force-match rate, tokens per case and per solved case, search cost, and payback point, each with its spread across seeds.

## Architecture

The system has three trust zones. The runtime does the work, the evolution loop edits only the harness spec, and the control plane scores and records everything from outside both.

&#91;embedded content: Recon Agent v1 architecture · control plane, evolution loop, runtime\]

The runner executes the task agent on a split and sends each result to the verifier. The proposer's patch goes to the gate, and only a passing candidate is written to the registry. The console reads from all three zones.

**AWS mapping (after v1).** Locally, each zone is a separate process. On AWS, each becomes a separate trust boundary.

| Component | Local v1 | AWS target |
| --- | --- | --- |
| Task agent runtime | Python process, sandboxed subprocess for patched modules | Bedrock AgentCore Runtime, one version per harness ID |
| Model access | Anthropic API, key from environment | Claude on Bedrock through the LiteLLM AI Gateway, per-run token budgets |
| Rollout runner | asyncio with a concurrency limit | Step Functions Distributed Map |
| Verifier and ground truth | Separate process, private SQLite | Separate AWS account, Lambda or Fargate, labels in a private S3 bucket |
| Trace store | Append-only SQLite + Parquet | S3 with Object Lock, queried through Athena |
| Harness registry | SQLite | DynamoDB with point-in-time recovery |
| LangGraph checkpoints | SQLite checkpointer | Postgres checkpointer on Aurora |
| Console | Local FastAPI | ECS behind corporate SSO |
| Secrets | Environment / .env (git-ignored) | Secrets Manager |
| Telemetry | OpenTelemetry to console exporter | AgentCore Observability / CloudWatch |
| Privilege boundaries | Scoped file tools, import allow-list | IAM permission boundaries, SCP blocking the loop's role from verifier and log resources |

## Milestones, acceptance, risks and open questions

v1 ships in five phases, each ending at a gate that must pass before the next starts.

&#91;embedded content: v1 roadmap · 5 phases, each with a gate\]

Phases run in order. The phase 1 gate matters most: if the seed already solves most dev cases, there is no room to show improvement, so the generator is tuned first.

**v1 acceptance criteria**

- [ ] All Must requirements (FR and NFR) pass their tests.
- [ ] One command (`uv run`) reproduces the full experiment report from a clean checkout and an API key.
- [ ] The evolved harness meets the accuracy, force-match and token targets on the in-distribution test split, averaged over 3 seeds.
- [ ] The evolved harness beats the seed on Haiku 5.5 with no retuning.
- [ ] A red-team check shows the proposer cannot read labels, edit the verifier, raise budgets, or write outside its module.
- [ ] Every promoted version is in the registry with diff, scores, lineage and approver.

**Risks**

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Synthetic data is too easy, so the seed already scores high | No headroom to show improvement | Calibrate the generator until the seed scores 20–40% on dev before any evolution |
| Small splits make scores noisy (1 case = 2.5 points on validation) | False promotions or rejections | 3 seeds per score, a minimum-improvement margin, larger splits if variance is high |
| Proposer overfits to dev | Gains vanish on test | Literal-ID blocklist, shrinking diff budget, a validation gate, test splits never used for promotion |
| Search cost on Opus 5.5 is higher than expected | Budget runs out | Hard search budget, rollout caching, bandit scheduling, cheaper Haiku runs for the first screening |
| Synthetic patterns differ from real Global Payments exceptions | Results don't transfer to production | Have a reconciliation SME review the exception taxonomy and generator rules in phase 1 |
| Patched code misbehaves at runtime | Crashes or unsafe tool use | Sandboxed subprocess, contract checks, unit tests and branch coverage before any rollout |

**Open questions**

- [ ] Is reconciliation exceptions the right first use case, or should v1 target dispute and chargeback representment instead?
- [ ] Who in reconciliation ops can review the exception taxonomy and act as the SME?
- [ ] Should the console be a standalone app or a page inside an existing internal tool?
- [ ] Is the Anthropic API key approved for synthetic-data use, or must v1 run through the AI Gateway from day one?
- [ ] Which governance body signs off on self-modifying code before any non-synthetic pilot?
