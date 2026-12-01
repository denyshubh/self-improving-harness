# 0002: Three trust zones, mapped to processes and capabilities

**Status:** Accepted, 2026-11-30

## Context
"Anything the optimizer can write to, it can eventually game." NFR-1 wants the verifier
and labels in a separate process with their own storage, and no write path from the
agent or proposer to the verifier, trace store or registry. v1 runs on one machine
under one OS user, so OS-level access control between zones is not available.

## Decision
Separation is enforced by **process boundaries where they are cheap and by capability
(what a component is handed) everywhere else**.

| Zone | What runs there | How it is isolated in v1 |
| --- | --- | --- |
| Control plane | Verifier + labels | Own process (`recon_taskpack.verifier.service`), own directory (`var/verifier`, mode 0700/0600), both databases opened read-only. Nothing else opens the labels file. |
| Control plane | Trace store, registry, gate | Own directory (`var/controlplane`). Only the orchestrator and console hold handles. Append-only and hash-chained. |
| Runtime | Task agent | Sees only its tools: read-only SQLite lookups, a calculator, one submit tool. |
| Runtime | Patched harness code | Separate sandboxed subprocess with no network, no file access, no secrets (ADR-0004). |
| Evolution loop | Proposer | Three tools over an in-memory copy of the parent harness. The write tool has no path parameter. |

The verifier's failure details are label-safe (ADR-0005), because they flow back into
the evolution loop by design.

## Consequences
- The red-team acceptance check is a test (`test_red_team_proposer_tools_cannot_escape_their_module`,
  the sandbox tests, the label-boundary tests), not a claim.
- A process running as the same OS user could still open `labels.sqlite` if it were
  handed arbitrary code execution outside the sandbox. Nothing in v1 gives the model
  that. The hard boundary is the AWS target: a separate account for the verifier, IAM
  permission boundaries and an SCP on the loop's role.
