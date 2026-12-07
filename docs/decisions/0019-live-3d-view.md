# 0019: Live view that tells the run as a story

**Status:** Accepted, 2026-12-07 (replaces the first design of 2026-12-03). Extends
ADR-0013 (console) and ADR-0018 (OpenTelemetry).

## Context
People want to watch a run while it happens and to explain it to others, many of whom
are not engineers. The first live view showed everything at once (modules, agents and
lineage in one scene, with engineering labels and abstract shapes). It was cluttered and
could not be explained to a non-technical audience. ADR-0018 still applies: no monitoring
side channel.

## Decision
- **One story, five scenes, one at a time.** The `/live` page tells a run as: *work*
  (the AI handles cases; a checker marks each right or wrong), *find the cause* (the
  analyst sorts the wrong cases into piles and picks the biggest one the playbook can
  fix), *write a fix* (the engineer rewrites one page of the playbook), *test* (the
  current and the trial playbook take the same exam, shown as two boards of green and
  red squares) and *decide* (a better playbook becomes the next step of a staircase;
  otherwise it is discarded). The camera glides between scenes, and a caption says in one
  sentence what is happening and why.
- **Plain words by default.** The harness is "the playbook" and its modules are four
  pages (what it reads, when to stop, how it uses tools, how it double-checks). The
  diagnoser, proposer and gate are the analyst, engineer and examiner. A "Technical
  names" switch adds the engineering name under each label, and a "Details" drawer holds
  clusters, gate checks, the event feed and telemetry status. A task pack may give
  `failure_titles` (optional member) to name its own failure reasons in plain words.
- **Two modes.** *Live* follows the newest run. *Guided tour* steps through any recorded
  run with Back, Play and Next, for presenting. A page opened mid-run skips quickly
  through the current round to catch up.
- **Built from parts, animated with a library.** three.js (0.187.0, MIT) renders small
  reusable parts (robot, case card, playbook page, exam board, staircase), one module per
  scene in `stage.js`. GSAP (3.15.1) drives every motion and the scene-to-scene timeline.
  Both are vendored under `console/static/vendor`, so the page needs no internet access
  and no build step. GSAP's licence is its standard no-charge licence: free for
  commercial use, but not an open-source licence.
- **Facts from the audit record, activity from OpenTelemetry** (unchanged). Scores,
  verdicts and decisions come from the registry and trace store (`/live/state`,
  `/live/rollouts`). The console is an OTLP/HTTP receiver at `/v1/traces`;
  `telemetry.live_endpoint` or `recon --live` adds a second trace exporter aimed at it.
  Spans only add the "working now" signals: a robot nods on each model or tool call, and
  the caption counts them. Spans are kept in a bounded in-memory ring with only their
  `gen_ai.*`, `harness.*` and `error.*` attributes. `/v1/metrics` and `/v1/logs` are
  acknowledged and dropped.
- **Polling, not a socket.** The page polls `/live/poll` every 0.8 s and refetches state
  only when a chain head moves.

## Consequences
- The story is told in beats that each take a few seconds. When events arrive faster than
  that (cached stages, simulated runs) the beats queue and play at three times the speed,
  so the picture can run behind the job by some seconds.
- A stage's result appears when the stage finishes. While a stage runs, the scene shows
  its robot working and, for the work and test scenes, cases arriving as they are scored.
- Version numbers on the page (v1, v2, ...) count accepted playbooks from the first one;
  the registry's version IDs are in the Details drawer.
- The receiver takes no credentials. The console binds to localhost; behind a proxy the
  `/v1/*` paths must be reachable only by the collector. Bodies are capped at 8 MB
  (32 MB after gzip).
- The page is read-only. Approve, reject and roll back stay on the authenticated pages.
