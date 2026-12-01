# 0004: Harness modules run in a locked-down subprocess

**Status:** Accepted, 2026-11-30

## Context
NFR-3: patched code runs in a sandboxed subprocess with no network except the
Anthropic API through the runtime's client. NFR-4: no new imports or permissions.

## Decision
One worker process per episode (`harness_core/sandbox/worker.py`), driven over stdio.
The model client and tools stay in the host, so module code needs no network at all.
Defences are layered:

1. **Static checks before anything runs** (AST): import allow-list, only the four
   hooks may be public, no `eval`/`exec`/`open`/`getattr`/dunder access, no async, no
   top-level side effects, size cap.
2. **Interpreter flags** `-I -S`: no site-packages, no user environment. The process
   gets an empty environment, so the API key is not present.
3. **Restricted builtins and a guarded `__import__`** for module code.
4. **Resource limits**: CPU seconds, zero file size, 32 file descriptors, no new
   processes, address space where the platform supports it.
5. **An audit hook** that denies socket, subprocess, ctypes, file and `os.*` events
   once modules are loaded.
6. **Host-side timeouts and size caps** per hook call; a hung worker is killed.

The worker also traces which module lines execute, which feeds the gate (ADR-0009).

## Consequences
- Startup is about 60 ms per episode, negligible beside a model call.
- Python-level sandboxing is defence in depth, **not a security boundary**. A
  determined interpreter escape is conceivable. The static checks make it hard to
  express, the gate and human approval sit behind it, and the production boundary is
  the AWS target (AgentCore Runtime, IAM). On a shared host, run the worker under an
  OS sandbox (container, `sandbox-exec`, bubblewrap) as well.
