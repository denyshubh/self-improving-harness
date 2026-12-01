"""Renders the experiment report as Markdown. Every score is a mean with its spread across seeds."""

from typing import Any

METHOD_TITLES = {
    "seed": "Seed harness",
    "evolved": "Evolved harness (gated)",
    "best_of_n": "Best-of-N (seed harness)",
    "reflection": "Prompt-only reflection",
    "ungated": "Ungated full rewrite",
}
SIMULATED_BANNER = (
    "> **Simulated run.** These numbers come from offline test doubles, not from Claude. "
    "They show the system works end to end and are not evidence about any model.\n"
)


def _pct(stats: dict[str, Any], key: str) -> str:
    return f"{100 * stats[key]:.1f} ± {100 * stats[key + '_spread']:.1f}"


def _tokens(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _table(scores: dict[str, dict[str, Any]], split: str) -> list[str]:
    lines = [
        "| Method | Accuracy % | Force-match % | Tokens / case | Tokens / solved | Seeds |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, by_split in scores.items():
        stats = by_split.get(split)
        if not stats:
            continue
        lines.append(
            f"| {METHOD_TITLES.get(name, name)} | {_pct(stats, 'pass_rate')} | {_pct(stats, 'force_match_rate')} | "
            f"{_tokens(stats['tokens_per_case'])} | {_tokens(stats['tokens_per_solved'])} | {stats['n_seeds']} |"
        )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    meta = report["metadata"]
    out = [f"# Recon Agent experiment report: {report['run_id']}", ""]
    if report.get("simulated"):
        out += [SIMULATED_BANNER]
    out += [
        f"- Started {report['started_at']}, finished {report.get('finished_at', 'n/a')}",
        f"- Models: task `{meta['models']['task']}`, transfer `{meta['models']['transfer']}`, optimizer `{meta['models']['optimizer']}`",
        f"- Dataset seed {meta['dataset'].get('seed')}, hash `{str(meta['dataset'].get('dataset_hash'))[:16]}`; "
        f"uv.lock `{str(meta.get('uv_lock_sha256'))[:16]}`; seeds per score: {meta['n_seeds']}",
        f"- Sampling: {meta['sampling']['task']}",
        "",
        "Scores are means over seeds, shown with the sample standard deviation. Test splits were scored only for this report.",
        "",
    ]
    for split, title in (("test_id", "In-distribution test"), ("test_ood", "Out-of-distribution test")):
        out += [f"## {title} (primary model)", "", *_table(report["scores"], split), ""]
    out += ["## Cross-model transfer (frozen harnesses, no retuning)", ""]
    for split in ("test_id", "test_ood"):
        out += [f"### {split}", "", *_table(report["transfer"], split), ""]

    evolution = report.get("evolution", {})
    out += [
        "## Search cost",
        "",
        f"- Evolution stopped after round {evolution.get('round')} ({evolution.get('stop_reason')}); "
        f"promoted patches: {len(evolution.get('promoted') or [])}",
        "",
        "| Method | Final harness | Search tokens | Notes |",
        "| --- | --- | ---: | --- |",
    ]
    for name, method in report["methods"].items():
        notes = "; ".join(method.get("notes", []))[:300] + (f" (N={method['n']})" if "n" in method else "")
        out.append(f"| {METHOD_TITLES.get(name, name)} | `{method['harness_version']}` | {method['search_tokens']:,} | {notes} |")
    payback = report.get("payback_cases")
    out += [
        "",
        "Runtime tokens (per case, above) and search tokens (this table) are reported separately.",
        f"Search payback: {'not reached (no per-solved-case saving)' if payback is None else f'{payback:,.0f} production cases'}.",
        "",
        "## Ablations (in-distribution test)",
        "",
    ]
    rows = report.get("ablations") or []
    if not rows:
        out.append("No accepted patches to ablate.")
    for row in rows:
        if "skipped" in row:
            out.append(f"- Removing `{row['removed']}` ({row['module']}): skipped, {row['skipped']}.")
        else:
            out.append(f"- Removing `{row['removed']}` ({row['module']}): accuracy {_pct(row['test_id'], 'pass_rate')} %.")
    integrity = report.get("integrity", {})
    out += [
        "",
        "## Integrity",
        "",
        f"- Trace store chain intact: {integrity.get('traces')}; head `{str(integrity.get('trace_head'))[:16]}`",
        f"- Registry chain intact: {integrity.get('registry')}; head `{str(integrity.get('registry_head'))[:16]}`",
        "",
    ]
    return "\n".join(out)
