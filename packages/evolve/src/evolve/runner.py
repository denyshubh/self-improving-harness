"""Rollout runner (F13, FR-25): runs a harness version over a split, in parallel, within caps.

Each case runs synchronously in a worker thread; an asyncio semaphore bounds
concurrency. API rate limits, timeouts and 5xx errors are retried with jittered
exponential backoff and are never scored as agent failures. A hard token cap stops a
batch cleanly. Finished rollouts are cached in the trace store, so a crashed or capped
batch resumes without repeating work.
"""

import asyncio
import logging
import random
import threading
import time
from dataclasses import dataclass, field

from controlplane.traces import RolloutRecord, TraceStore, cache_key
from evolve.config import Settings
from evolve.models import ConfigError, ModelFactory, is_config_error, is_infra_error, is_request_error
from harness_core.middleware import EpisodeLimits
from harness_core.runtime import EpisodeResult, run_episode
from harness_core.store import HarnessStore, LoadedHarness
from harness_core.taskpack import Case, TaskPack, VerifierClient, process_flags
from harness_core.telemetry import (
    ATTR_HARNESS_VERSION,
    ATTR_MODEL,
    ATTR_PURPOSE,
    ATTR_RUN_ID,
    ATTR_SPLIT,
    internal_span,
    record_episode,
    record_hook_errors,
    record_rollout_tokens,
)

log = logging.getLogger(__name__)


class BudgetExhausted(RuntimeError):
    """A hard token cap was reached; the batch stopped cleanly (NFR-8)."""


class RolloutIncomplete(RuntimeError):
    """Some cases could not be run after retries. Completed cases are cached; rerun to finish."""


class EpisodeAborted(RuntimeError):
    """An episode ended before the model was ever called (for example during shutdown).

    That says nothing about the agent or the harness, so it is never scored or stored.
    """


@dataclass(frozen=True)
class RolloutRequest:
    run_id: str
    purpose: str
    harness_version: str
    split: str
    seeds: tuple[int, ...]
    model_role: str = "task"
    case_ids: tuple[str, ...] | None = None
    prompt_addendum: str = ""
    use_cache: bool = True


@dataclass
class BatchResult:
    records: list[RolloutRecord] = field(default_factory=list)
    new_tokens: int = 0
    cached: int = 0
    executed: int = 0
    invariant_problems: list[str] = field(default_factory=list)


class RolloutRunner:
    def __init__(
        self,
        *,
        settings: Settings,
        taskpack: TaskPack,
        harness_store: HarnessStore,
        trace_store: TraceStore,
        verifier: VerifierClient,
        models: ModelFactory,
    ) -> None:
        self._settings = settings
        self._taskpack = taskpack
        self._harnesses = harness_store
        self._traces = trace_store
        self._verifier = verifier
        self._models = models
        self._dataset_hash = str(taskpack.dataset_manifest().get("dataset_hash", ""))
        self._limits = EpisodeLimits(settings.runtime.max_turns, settings.runtime.max_tokens_per_case)

    def run(self, request: RolloutRequest) -> BatchResult:
        """Run the batch to completion, or raise ``BudgetExhausted`` / ``RolloutIncomplete``."""
        attrs = {
            ATTR_PURPOSE: request.purpose, ATTR_SPLIT: request.split, ATTR_HARNESS_VERSION: request.harness_version,
            ATTR_RUN_ID: request.run_id, ATTR_MODEL: self._models.get(request.model_role).model_id,
        }  # fmt: skip
        with internal_span("rollout batch", attrs) as span:
            # asyncio.run starts from a copy of this context, so episode spans nest under this one.
            result = asyncio.run(self._run(request))
            span.set_attributes({"harness.rollouts.executed": result.executed, "harness.rollouts.cached": result.cached,
                                 "harness.rollouts.new_tokens": result.new_tokens})  # fmt: skip
            return result

    async def _run(self, request: RolloutRequest) -> BatchResult:
        harness = self._harnesses.get(request.harness_version)
        cases = list(self._taskpack.cases(request.split))
        if request.case_ids is not None:
            wanted = set(request.case_ids)
            cases = [case for case in cases if case.case_id in wanted]
        if not cases:
            raise ConfigError(f"split {request.split!r} has no cases to run")
        model_name = self._models.name(request.model_role)
        result = BatchResult()
        lock = threading.Lock()
        spent = 0
        failures: list[str] = []
        capped = False
        semaphore = asyncio.Semaphore(self._settings.runner.concurrency)
        cap = self._settings.runner.max_tokens_per_batch

        async def one(case: Case, seed: int) -> None:
            nonlocal spent, capped
            key = cache_key(request.harness_version, case.case_id, seed, model_name, self._dataset_hash, request.prompt_addendum)
            if request.use_cache and (hit := await asyncio.to_thread(self._traces.cached, key)) is not None:
                with lock:
                    result.records.append(self.annotate(hit))
                    result.cached += 1
                return
            async with semaphore:
                with lock:
                    if capped or spent >= cap:
                        capped = True
                        return
                try:
                    record = await asyncio.to_thread(self._run_case, request, harness, case, seed, model_name)
                except ConfigError:
                    raise
                except Exception as exc:
                    if not is_infra_error(exc) and not isinstance(exc, EpisodeAborted):
                        raise
                    log.warning("case %s seed %s failed after retries: %s", case.case_id, seed, type(exc).__name__)
                    with lock:
                        failures.append(f"{case.case_id}#{seed}: {type(exc).__name__}")
                    return
                with lock:
                    result.records.append(record)
                    result.executed += 1
                    result.new_tokens += record.total_tokens
                    spent += record.total_tokens

        tasks = [asyncio.create_task(one(case, seed)) for seed in request.seeds for case in cases]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if capped:
            raise BudgetExhausted(f"batch token cap of {cap} reached after {spent} tokens; rerun to resume from the cache")
        if failures:
            raise RolloutIncomplete(f"{len(failures)} rollouts failed on infrastructure errors: {failures[:5]}")
        result.records.sort(key=lambda r: (r.seed, r.case_id))
        for seed in request.seeds:
            submissions = {r.case_id: r.submission for r in result.records if r.seed == seed}
            result.invariant_problems += await asyncio.to_thread(self._verifier.run_invariants, submissions)
        return result

    def annotate(self, record: RolloutRecord) -> RolloutRecord:
        """Fill in the pack's process flags on a rollout stored before the pack defined them."""
        if record.flags or getattr(self._taskpack, "process_flags", None) is None:
            return record
        try:
            case = self._taskpack.get_case(record.case_id)
        except KeyError:
            return record
        return record.model_copy(update={"flags": process_flags(self._taskpack, case, record.submission, record.events)})

    def _run_case(self, request: RolloutRequest, harness: LoadedHarness, case: Case, seed: int, model_name: str) -> RolloutRecord:
        handle = self._models.get(request.model_role, seed)
        runner_cfg = self._settings.runner
        retries = 0
        while True:
            try:
                episode = run_episode(
                    model=handle.model,
                    model_name=model_name,
                    taskpack=self._taskpack,
                    case=case,
                    harness=harness,
                    limits=self._limits,
                    prompt_addendum=request.prompt_addendum,
                    extra_middleware=handle.middleware,
                    provider=handle.provider,
                    request_model=handle.model_id,
                )
                break
            except Exception as exc:
                if is_config_error(exc):
                    raise ConfigError(f"the API rejected the configured model or credentials: {type(exc).__name__}") from exc
                if is_request_error(exc):
                    # The request itself was invalid, typically a history a module mangled.
                    # That is the harness's failure, so it is scored, not retried.
                    episode = EpisodeResult(
                        case_id=case.case_id, harness_version=harness.version_id, submission=None,
                        stop_reason=f"error:{type(exc).__name__}", turns=0, input_tokens=0, output_tokens=0,
                        latency_s=0.0,
                    )  # fmt: skip
                    break
                if not is_infra_error(exc) or retries >= runner_cfg.max_infra_retries:
                    raise
                delay = min(runner_cfg.backoff_max_s, runner_cfg.backoff_base_s * 2**retries)
                time.sleep(delay * random.uniform(0.5, 1.0))  # noqa: S311 - jitter, not security
                retries += 1
        if episode.turns == 0 and episode.stop_reason == "ended" and not episode.events:
            raise EpisodeAborted(f"{case.case_id}: the episode ended before any model call")
        verdict = self._verifier.verify(case.case_id, episode.submission, episode.stop_reason)
        record_episode(
            outcome="passed" if verdict.passed else "failed", reason=verdict.reason, split=case.split,
            harness_version=harness.version_id, request_model=handle.model_id, provider=handle.provider, duration_s=episode.latency_s,
        )  # fmt: skip
        record_rollout_tokens(
            purpose=request.purpose, input_tokens=episode.input_tokens, output_tokens=episode.output_tokens, request_model=handle.model_id
        )
        record_hook_errors([str(e.get("module")) for e in episode.hook_errors], harness.version_id)
        return self._traces.record(
            RolloutRecord(
                run_id=request.run_id,
                purpose=request.purpose,
                harness_version=harness.version_id,
                case_id=case.case_id,
                split=case.split,
                seed=seed,
                model=model_name,
                dataset_hash=self._dataset_hash,
                prompt_addendum=request.prompt_addendum,
                submission=episode.submission,
                stop_reason=episode.stop_reason,
                turns=episode.turns,
                input_tokens=episode.input_tokens,
                output_tokens=episode.output_tokens,
                latency_s=episode.latency_s,
                passed=verdict.passed,
                reason=verdict.reason,
                detail=verdict.detail,
                force_match=verdict.force_match,
                invariants=verdict.invariants,
                events=episode.events,
                hook_errors=episode.hook_errors,
                executed_lines=episode.executed_lines,
                flags=process_flags(self._taskpack, case, episode.submission, episode.events),
                infra_retries=retries,
            )
        )
