# 0013: Console scope and authentication

**Status:** Accepted, 2026-11-30

## Decision
- FastAPI with server-rendered Jinja templates (autoescaped), no JavaScript build, no
  external assets. Views: dashboard, cases, case view (exception, proposed resolution,
  evidence and verifier result side by side), runs, registry, version, any-two diff,
  lineage export.
- The console reads the control plane and the public case data. **It never opens the
  labels.**
- **Mutating actions** (approve, reject, roll back) require HTTP Basic credentials.
  The username is recorded as the approver; the password must equal
  `RECON_CONSOLE_TOKEN`. With no token configured they are disabled. Cross-site form
  posts are refused (Origin and Sec-Fetch-Site checks).
- After a decision the console resumes the run in a background thread; a failure is
  written to the run's event log with the CLI command to retry.
- Binds to 127.0.0.1 by default.

## Consequences
- The shared token proves authority, not identity: the recorded username is
  self-declared. That is acceptable on a single-operator laptop and not beyond it.
  The AWS target puts the console behind corporate SSO and takes identity from it.
- Standalone app vs a page in an existing tool remains an open question in the
  requirement; nothing here blocks either.
