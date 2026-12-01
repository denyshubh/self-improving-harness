# 0007: How Claude models are called

**Status:** Accepted, 2026-11-30

## Decision
- **Models live in config** (`config/default.toml`): task `claude-sonnet-5-5`, transfer
  `claude-haiku-5-5`, optimizer `claude-opus-5-5`. Moving models is a config change.
- **No sampling parameters.** These models reject non-default `temperature`/`top_p`/
  `top_k` and always think adaptively. The one quality knob sent is
  `output_config.effort` (task and transfer `medium`, optimizer `high`). The recorded
  "sampling settings" (NFR-11) are effort, thinking mode and max output tokens.
- **Seeds are repeat indices.** The API takes no seed, so "3 seeds" means three
  independent repeats; spread across them is real sampling variance.
- **No forced tool choice.** Sonnet 5.5 and Opus 5.5 reject it, so the diagnoser gets
  its structured labels through an ordinary tool the prompt tells it to call, and no
  code uses `with_structured_output` or `response_format`.
- **History rewriting and thinking blocks.** Claude binds each thinking block to the
  conversation prefix that produced it and rejects replayed blocks after earlier
  turns change. A Context module rewrites history by design. So: while no module has
  rewritten anything, history is sent untouched (append-only, cache friendly, which
  is the seed's behaviour); from the first rewrite on, the adapter sends a text and
  tool-call view with every thinking block removed, the documented compatible form.
  Notes and stop feedback are appended to the real history, never injected per
  request. The cost of rewriting (lost reasoning, cache resets) therefore shows up in
  measured tokens and accuracy, where the gate can see it.
- **Refusals are a distinct stop reason** (`refusal`) and score as failures.
  **Server-side refusal fallback is deliberately not enabled**: it would silently
  answer with a different model and corrupt per-model measurements, which are the
  point of this system. This departs from the usual default for these models.
- **Prompt caching** is on (`AnthropicPromptCachingMiddleware`). Token metrics count
  all tokens regardless of caching, so scores do not depend on cache luck.
- **Errors**: 408/409/429/5xx and connection errors are retried by the SDK and then by
  the runner with jittered backoff, and never scored. 401/403/404 stop the run as a
  configuration error. A 400 is scored against the harness that built the request.
- The API key comes only from the environment or a git-ignored `.env`; it is never
  stored in settings, logs, traces or the console.

## Consequences
- Live verification so far: three dev cases on Sonnet 5.5 with the seed harness. The
  optimizer path (diagnoser and proposer on Opus 5.5) is covered by tests with
  scripted models but has not been exercised against the live API.
