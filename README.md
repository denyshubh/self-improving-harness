# Recon Agent: a self-improving reconciliation harness

A LangChain agent on Claude resolves merchant settlement exceptions. Around it, an
evolution loop rewrites the agent's **harness code** (never its prompt or weights) and
promotes a change only when a deterministic, read-only verifier says it helps and a
person approves it.

Requirement: [docs/requirements.md](docs/requirements.md). Every design decision is
recorded in [docs/decisions](docs/decisions/README.md).

## Status

| | |
| --- | --- |
| Built | All 17 features, every Must requirement, and Shoulds FR-17, FR-26, FR-32 |
| Verified offline | 144 tests, 90% branch coverage, ruff and pyright clean, full loop and experiment report on simulated models |
| Paper alignment | Seed-relative token budget (B_tok), two-stage gate on validation then dev, recurring-cluster rule, full-trajectory search for the optimizer, one-shot ungated rewrite ([ADR-0017](docs/decisions/0017-paper-alignment-and-multi-use-case.md)) |
| Observability | OpenTelemetry GenAI conventions for spans and metrics, OTLP export ([ADR-0018](docs/decisions/0018-opentelemetry.md)) |
| Verified live | Seed harness on dev with `claude-sonnet-5-5`: 21 of 60 (35%), inside the 20-40% calibration target; all failures are the seed's turn limit ([ADR-0015](docs/decisions/0015-difficulty-calibration.md)) |
| Not yet done | Evolution run and full paid experiment, three-seed baseline, live diagnoser/proposer run, FR-24 merge step. See [ADR-0014](docs/decisions/0014-scope-and-deferred-work.md) |

## Quick start

Needs [uv](https://docs.astral.sh/uv/) **0.13.10** exactly (`uv self update`, or prefix
commands with `uvx --from uv==0.13.10`). uv installs Python 3.15.2 itself.

```bash
uv sync
```

```bash
uv run recon init
```

`init` generates the synthetic dataset and registers the seed harness. Then either run
offline with the simulated test doubles:

```bash
RECON_MODELS__PROVIDER=simulated RECON_EVOLUTION__DIAGNOSER=heuristic uv run recon evolve start
```

or against Claude. Put `ANTHROPIC_API_KEY` in a git-ignored `.env` (see `.env.example`):

```bash
uv run recon run --split dev --case CASE-0001 --seeds 1
```

## Commands

| Command | What it does |
| --- | --- |
| `recon init` | Generate data and labels, register the seed harness as default |
| `recon run --split S [--version V] [--role task\|transfer]` | Score a harness on a split |
| `recon evolve start` | Run diagnose -> propose -> validate; pauses for approval |
| `recon evolve approve\|reject RUN --approver NAME` | Record the human decision and continue |
| `recon evolve resume\|status RUN` | Continue after a crash; inspect a run |
| `recon evolve close RUN` | End a run at its current round; a pending decision is still applied |
| `recon experiment --approver NAME` | Whole protocol and comparison report in one command |
| `recon registry list\|export\|diff A B\|rollback V` | Inspect versions, export lineage, roll back |
| `recon verify-chain` | Recompute the trace-store and registry hash chains |
| `recon export-traces FILE` | Parquet export of every rollout |
| `recon console` | Operator console on http://127.0.0.1:8321; live view at `/live` |
| `recon --live <command>` | Also send OpenTelemetry spans to the console's live view |

`recon experiment` spends real money on a real provider: every split, several seeds,
five methods and a transfer run. Check `config/default.toml` budgets first.

## How it fits together

```
 control plane (scores and records; nothing here is editable by the loop)
 ┌───────────────────────────────────────────────────────────────────────┐
 │ verifier process + labels │ trace store │ registry + audit log │ gate │
 └────────────▲──────────────────────▲──────────────▲────────────────▲───┘
              │ verdicts             │ rollouts     │ versions       │ pass/fail
 evolution loop (LangGraph)          │              │                │
 ┌───────────────────────────────────┴──────────────┴────────────────┴───┐
 │ evaluate → diagnose → propose → validate → approve (human) → deploy   │
 └────────────┬──────────────────────────────────────────────────────────┘
              │ one-module patch, as a new content-addressed harness version
 runtime      ▼
 ┌───────────────────────────────────────────────────────────────────────┐
 │ task agent (LangChain create_agent on Claude) + read-only recon tools │
 │ harness middleware: budgets, then hooks                               │
 │   context · control · action · verify  → sandboxed subprocess         │
 └───────────────────────────────────────────────────────────────────────┘
```

| Package | Contents |
| --- | --- |
| `packages/harness-core` | Hook contract, static checks, sandbox, version store, LangChain adapter, runtime, seed harness |
| `packages/recon-taskpack` | Data generator, read-only store, tools, prompts, verifier, reference solver, simulated analyst |
| `packages/controlplane` | Hash-chained tables, trace store, registry, metrics, promotion gate |
| `packages/evolve` | Config, model factory, runner, diagnoser, proposer, orchestrator, baselines, experiment, CLI |
| `packages/console` | FastAPI operator console |

### The harness

Four files, each defining any of four hooks over plain JSON:

| Module | Typical hooks | Seed behaviour (FR-6) |
| --- | --- | --- |
| `context.py` | `pre_turn` rewrites what the model sees | Full raw history |
| `control.py` | `pre_turn` stops or nudges | Fixed 12-turn limit |
| `action.py` | `pre_tool`, `post_tool` rewrite calls and output | Raw tool output |
| `verify.py` | `pre_stop` can send the agent back | Pass-through |

The contract is documented in `harness_core/contract.py`; the proposer reads the same text.

### Adding a second use case

Implement the `TaskPack` and `VerifierClient` protocols in `harness_core/taskpack.py`
(tools, prompts, cases, a verifier process, a blocklist), then point
`taskpack.factory` at it. Nothing in `harness-core`, `controlplane` or `evolve` changes.

Optional members, all looked up only if present:

| Member | Use |
| --- | --- |
| `split_roles` | Your split names for dev, validation, test and the primary test split. Checked before any spend |
| `split_titles` | Split names as they appear in reports |
| `seed_dir` | Your own seed harness instead of the generic one |
| `blocked_patterns` | Regexes a patch must not match (FR-20) |
| `process_flags(case, submission, events)` | Per-episode process checks, reported as rates (recon: `unverified_submission`) |
| `guarded_flags` | Process flags the promotion gate must not let rise |

Run each use case with its own config file (`RECON_CONFIG`) and `paths.var_dir`, so its
data, labels, registry and traces stay separate. Calibrate the seed to 20-40% on dev
before evolving (ADR-0015), and keep `gate.max_tokens_ratio_to_seed` at 1.0 unless a
recorded decision loosens it.

## Configuration and secrets

`config/default.toml` holds every model ID and budget. Override with
`RECON_<SECTION>__<KEY>` environment variables or `.env`. The API key is read only from
the environment; it is never written to settings, logs, traces or the console.
Console approve/reject/rollback needs `RECON_CONSOLE_TOKEN`; without it they are disabled.

### Telemetry

All tracing and monitoring is OpenTelemetry ([ADR-0018](docs/decisions/0018-opentelemetry.md)).
Spans follow the GenAI conventions (`invoke_agent`, `chat`, `execute_tool`), plus
`evolve {stage}`, `rollout batch` and `promotion gate`. Metrics include
`gen_ai.client.token.usage`, `gen_ai.client.operation.duration` and `harness.*`
counters. To export to a collector:

```bash
RECON_TELEMETRY__EXPORTER=otlp OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 uv run recon evolve start
```

Standard `OTEL_*` variables take precedence. Message content is never recorded.

### Live view

The console's `/live` page tells a run as a five-scene story in plain words
([ADR-0019](docs/decisions/0019-live-3d-view.md)): the AI works through cases, the analyst
finds the most common fixable cause, the engineer rewrites one page of the playbook (the
harness), the current and trial playbooks take the same exam, and a better one becomes
the next version. Start the console, then start the job with `--live`:

```bash
uv run recon console
```

```bash
uv run recon --live evolve start
```

**Live** follows the newest run. **Guided tour** steps through any recorded run with
Back, Play and Next (arrow keys and space), which is the mode for presenting. "Technical
names" adds the engineering name under each label, and "Details" shows clusters, gate
checks and the event feed.

`--live` adds a second OTLP trace exporter aimed at the console (`/v1/traces`), next to
whatever `telemetry.exporter` sends. Set `telemetry.live_endpoint` to make it permanent,
or forward traces to the console from your collector. Scores and decisions are read from
the registry and trace store, not from telemetry. The page uses three.js and GSAP, both
vendored; GSAP is free for commercial use under its own no-charge licence, which is not
an open-source licence.

## Safety properties, and the test that holds each

| Property | Where it is tested |
| --- | --- |
| Proposer cannot read labels, edit the verifier, raise budgets or write outside its module | `test_red_team_proposer_tools_cannot_escape_their_module` |
| Patched code has no network, files, processes or secrets | `test_sandbox_denies_hostile_module_code`, `test_sandbox_has_no_secrets_and_kills_runaway_hooks` |
| Budgets bind whatever the modules do | `test_runtime_budgets_bind_even_if_modules_never_stop` |
| Trace store and registry are append-only and tamper-evident | `test_chain_is_append_only_and_detects_tampering` |
| Every case has one answer derivable without labels | `test_every_case_is_solvable_from_public_data_alone` |
| No card-like numbers in any data | `test_no_card_like_numbers_anywhere` |
| API outages are never scored as agent failures | `test_runner_retries_infra_errors_without_scoring_them` |
| Nothing is promoted without a recorded human decision | `test_evolution_loop_end_to_end_with_approval_resume_and_rollback` |
| Test splits are never used during evolution | same test |

## Development

```bash
uv run pytest --cov
```

```bash
uv run ruff check packages tests
```

```bash
uv run pyright
```

CI (`.github/workflows/ci.yml`) runs `uv sync --locked`, lint, format check, types and
tests on simulated models.

## Resolved versions (locked 2026-11-30)

| Component | Version | Component | Version |
| --- | --- | --- | --- |
| uv | 0.13.10 | Python | 3.15.2 |
| langchain | 1.5.2 | langchain-core | 1.8.5 |
| langchain-anthropic | 1.7.13 | anthropic | 2.14.0 |
| langgraph | 1.2.24 | langgraph-checkpoint-sqlite | 3.1.3 |
| pydantic | 2.14.4 | pydantic-settings | 2.16.3 |
| fastapi | 0.165.0 | uvicorn | 0.55.0 |
| jinja2 | 3.1.6 | python-multipart | 0.0.34 |
| pyarrow | 26.0.1 | opentelemetry-api / -sdk | 1.45.2 |
| python-dotenv | 1.2.4 | httpx (tests) | 0.29.0 |
| pytest | 9.2.0 | pytest-cov / coverage | 7.1.0 / 7.18.0 |
| ruff | 0.17.6 | pyright | 1.1.414 |

All direct dependencies are pinned with `==`; transitive ones by `uv.lock`.
