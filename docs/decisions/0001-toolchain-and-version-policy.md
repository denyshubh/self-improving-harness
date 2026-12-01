# 0001: Toolchain and version policy

**Status:** Accepted, 2026-11-30

## Context
The requirement asks for `uv`, the latest stable releases as of 30 Nov 2026, and strict
pinning. The machine had uv 0.9.26, which predates Python 3.15 and cannot install it.

## Decision
- **uv 0.13.10**, pinned with `required-version = "==0.13.10"` in the root `pyproject.toml`.
  An older uv refuses to run, which is the point. The build was driven with
  `uvx --from uv==0.13.10 uv ...` so the system uv was not modified.
- **CPython 3.15.2**, pinned in `.python-version`, with `requires-python = "==3.15.*"`.
  Every compiled dependency ships a 3.15 wheel (checked on PyPI before choosing).
- **Every direct dependency is pinned with `==`** to the latest release on PyPI on
  2026-11-30. Transitive dependencies are pinned by the committed `uv.lock`. CI runs
  `uv sync --locked`, which fails when the lockfile is stale.
- **uv workspace** with five members (`harness-core`, `recon-taskpack`, `controlplane`,
  `evolve`, `console`) plus a non-packaged root project that depends on all five, so a
  plain `uv sync` installs everything and `uv run recon` works from a clean checkout.
- Build backend `uv_build==0.13.10`.
- Quality tools: ruff (lint and format), pyright (standard mode, source packages),
  pytest with branch coverage.

## Consequences
- Anyone on an older uv must run `uv self update` (or use the `uvx` form) first.
- Upgrades are deliberate: bump pins, `uv lock`, re-score seed and promoted harnesses
  (version rule 4), update the table in the README.
- Dependency floors in the requirement (langchain 1.5.2, langchain-anthropic 1.7.13,
  langgraph 1.2.24) turned out to be the current latest, so floor and pin coincide.
