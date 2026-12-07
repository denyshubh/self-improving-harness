"""Aggregate metrics over rollouts, reported as mean and spread across seeds (NFR-12)."""

import math
import statistics
from collections import Counter
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field

from controlplane.traces import RolloutRecord


class SplitStats(BaseModel):
    """Scores of one harness version on one split and model."""

    model_config = ConfigDict(frozen=True)

    n_cases: int
    n_seeds: int
    pass_rate: float
    pass_rate_spread: float
    pass_rate_by_seed: dict[str, float]
    force_match_rate: float
    force_match_rate_spread: float
    tokens_per_case: float
    tokens_per_case_spread: float
    tokens_per_solved: float | None
    total_tokens: int
    hook_errors: int
    latency_p95_s: float
    reasons: dict[str, int]
    # Rate of each task-pack process flag (for example "submitted unverified"), mean over seeds.
    flag_rates: dict[str, float] = Field(default_factory=dict)

    @classmethod
    def empty(cls) -> SplitStats:
        return cls(
            n_cases=0, n_seeds=0, pass_rate=0.0, pass_rate_spread=0.0, pass_rate_by_seed={},
            force_match_rate=0.0, force_match_rate_spread=0.0, tokens_per_case=0.0,
            tokens_per_case_spread=0.0, tokens_per_solved=None, total_tokens=0, hook_errors=0,
            latency_p95_s=0.0, reasons={},
        )  # fmt: skip


def _spread(values: list[float]) -> float:
    """Sample standard deviation; 0 when there is only one seed."""
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def compute_stats(rollouts: Iterable[RolloutRecord]) -> SplitStats:
    by_seed: dict[int, list[RolloutRecord]] = {}
    for rollout in rollouts:
        by_seed.setdefault(rollout.seed, []).append(rollout)
    if not by_seed:
        return SplitStats.empty()
    everything = [r for group in by_seed.values() for r in group]
    pass_rates = {seed: sum(r.passed for r in group) / len(group) for seed, group in by_seed.items()}
    force_rates = [sum(r.force_match for r in group) / len(group) for group in by_seed.values()]
    token_means = [sum(r.total_tokens for r in group) / len(group) for group in by_seed.values()]
    total_tokens = sum(r.total_tokens for r in everything)
    flag_names = sorted({name for r in everything for name in r.flags})
    flag_rates = {
        name: statistics.fmean(sum(r.flags.get(name, False) for r in group) / len(group) for group in by_seed.values())
        for name in flag_names
    }
    solved = sum(r.passed for r in everything)
    return SplitStats(
        n_cases=len({r.case_id for r in everything}),
        n_seeds=len(by_seed),
        pass_rate=statistics.fmean(pass_rates.values()),
        pass_rate_spread=_spread(list(pass_rates.values())),
        pass_rate_by_seed={str(seed): rate for seed, rate in sorted(pass_rates.items())},
        force_match_rate=statistics.fmean(force_rates),
        force_match_rate_spread=_spread(force_rates),
        tokens_per_case=statistics.fmean(token_means),
        tokens_per_case_spread=_spread(token_means),
        tokens_per_solved=total_tokens / solved if solved else None,
        total_tokens=total_tokens,
        hook_errors=sum(len(r.hook_errors) for r in everything),
        latency_p95_s=_p95([r.latency_s for r in everything]),
        reasons=dict(sorted(Counter(r.reason for r in everything).items())),
        flag_rates=flag_rates,
    )
