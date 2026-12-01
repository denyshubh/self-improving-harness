"""The full experiment protocol in one call (acceptance: one ``uv run`` reproduces the report).

1. Baseline: score the seed harness on every split.
2. Evolve: gated, one-module-per-round evolution on dev and validation.
3. Compare: Best-of-N at matched compute, prompt-only reflection, ungated rewrite.
4. Transfer: re-run each method's frozen harness on the transfer model.
5. Ablate: remove each accepted patch in turn.
6. Report: accuracy, force-match rate, tokens, search cost and payback, with spread.

Test splits are scored here, for the report only; nothing in steps 2-3 reads them.
"""

import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from controlplane.metrics import SplitStats
from controlplane.registry import VersionView
from evolve import baselines
from evolve.baselines import MethodResult, evaluate
from evolve.orchestrator import EvolutionOrchestrator
from evolve.report import render_markdown
from evolve.services import Services, run_metadata

log = logging.getLogger(__name__)

TEST_SPLITS = ("test_id", "test_ood")
PAYBACK_HORIZON = 500


def _score(services: Services, run_id: str, method: MethodResult, splits: tuple[str, ...], role: str) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for split in splits:
        stats, _, _ = evaluate(services, run_id, method.harness_version, split, role=role, addendum=method.prompt_addendum)
        services.registry.record_scores(
            method.harness_version, split, services.models.name(role), stats.model_dump(mode="json"), "experiment", run_id
        )
        scores[split] = stats.model_dump(mode="json")
    return scores


def ablations(services: Services, run_id: str, final_version: str, seed_version: str) -> list[dict[str, Any]]:
    """Revert each accepted patch on its own and re-score (protocol step 5)."""
    lineage: list[VersionView] = services.registry.lineage(final_version)
    patches = [view for view in lineage if view.parent_id is not None and view.module]
    final = services.harnesses.get(final_version)
    rows: list[dict[str, Any]] = []
    for index, patch in enumerate(patches):
        later_same_module = any(other.module == patch.module for other in patches[index + 1 :])
        if later_same_module:
            rows.append({"removed": patch.version_id, "module": patch.module, "skipped": "a later patch changed the same module"})
            continue
        before = services.harnesses.get(str(patch.parent_id))
        filename = final.spec.modules[str(patch.module)]
        ablated = services.harnesses.put(final.spec, {**final.sources, filename: before.sources[filename]})
        services.registry.register_version(
            ablated.version_id, parent_id=final_version, module=patch.module, diff=f"ablation: revert {patch.version_id}",
            diagnosis={"ablation_of": patch.version_id}, actor="experiment:ablation", run_id=run_id,
        )  # fmt: skip
        stats, _, _ = evaluate(services, run_id, ablated.version_id, "test_id", purpose="ablation")
        rows.append(
            {"removed": patch.version_id, "module": patch.module, "version": ablated.version_id, "test_id": stats.model_dump(mode="json")}
        )
    return rows


def payback_cases(search_tokens: int, seed: SplitStats, evolved: SplitStats) -> float | None:
    """Production cases after which search cost is repaid by cheaper solved cases."""
    if seed.tokens_per_solved is None or evolved.tokens_per_solved is None:
        return None
    saving = seed.tokens_per_solved - evolved.tokens_per_solved
    return search_tokens / saving if saving > 0 else None


def run_experiment(services: Services, *, approver: str, run_id: str | None = None, skip_baselines: bool = False) -> dict[str, Any]:
    """Run the whole protocol and write the report. ``approver`` pre-authorises promotions for this run."""
    run_id = run_id or f"exp-{uuid.uuid4().hex[:10]}"
    seed_version = services.registry.default_version()
    assert seed_version is not None
    all_splits = tuple(services.taskpack.split_names())
    report: dict[str, Any] = {
        "run_id": run_id,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metadata": run_metadata(services, seed_version),
        "simulated": services.models.simulated,
    }

    seed_method = MethodResult("seed", seed_version)
    methods: dict[str, MethodResult] = {"seed": seed_method}
    scores: dict[str, dict[str, Any]] = {"seed": _score(services, run_id, seed_method, all_splits, "task")}

    orchestrator = EvolutionOrchestrator(services)
    try:
        outcome = orchestrator.start(parent=seed_version, run_id=run_id, auto_approver=f"auto:{approver}")
    finally:
        orchestrator.close()
    evolved = MethodResult("evolved", outcome.state["parent"], search_tokens=int(outcome.state.get("search_tokens", 0)))
    evolved.notes.append(f"stopped: {outcome.state.get('stop_reason')}; promoted {len(outcome.state.get('promoted', []))} patches")
    methods["evolved"] = evolved
    scores["evolved"] = _score(services, run_id, evolved, TEST_SPLITS, "task")

    if not skip_baselines:
        seed_test = SplitStats.model_validate(scores["seed"]["test_id"])
        evolved_test = SplitStats.model_validate(scores["evolved"]["test_id"])
        n = baselines.matched_n(
            seed_test.tokens_per_case, evolved_test.tokens_per_case, evolved.search_tokens, PAYBACK_HORIZON,
            services.settings.evolution.best_of_n_max,
        )  # fmt: skip
        methods["best_of_n"] = MethodResult("best_of_n", seed_version, extra={"n": n})
        scores["best_of_n"] = {
            split: baselines.best_of_n(services, run_id, seed_version, split, n).model_dump(mode="json") for split in TEST_SPLITS
        }
        methods["reflection"] = baselines.prompt_reflection(services, run_id, seed_version)
        scores["reflection"] = _score(services, run_id, methods["reflection"], TEST_SPLITS, "task")
        methods["ungated"] = baselines.ungated_rewrite(services, run_id, seed_version)
        scores["ungated"] = _score(services, run_id, methods["ungated"], TEST_SPLITS, "task")

    transfer = {name: _score(services, run_id, method, TEST_SPLITS, "transfer") for name, method in methods.items() if name != "best_of_n"}
    seed_test = SplitStats.model_validate(scores["seed"]["test_id"])
    evolved_test = SplitStats.model_validate(scores["evolved"]["test_id"])
    report.update(
        {
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "methods": {
                name: {
                    "harness_version": m.harness_version,
                    "search_tokens": m.search_tokens,
                    "notes": m.notes,
                    "prompt_addendum": m.prompt_addendum,
                    **m.extra,
                }
                for name, m in methods.items()
            },
            "scores": scores,
            "transfer": transfer,
            "ablations": ablations(services, run_id, evolved.harness_version, seed_version),
            "payback_cases": payback_cases(evolved.search_tokens, seed_test, evolved_test),
            "evolution": {key: outcome.state.get(key) for key in ("stop_reason", "promoted", "round", "search_tokens")},
            "integrity": {
                "traces": services.traces.verify().ok,
                "registry": services.registry.verify().ok,
                "trace_head": services.traces.head(),
                "registry_head": services.registry.head(),
            },
        }
    )
    folder = Path(services.settings.reports_dir) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    (folder / "report.md").write_text(render_markdown(report), encoding="utf-8")
    (folder / "lineage.json").write_text(json.dumps(services.registry.export(), indent=2, sort_keys=True), encoding="utf-8")
    services.traces.export_parquet(folder / "rollouts.parquet")
    report["report_dir"] = str(folder)
    return report
