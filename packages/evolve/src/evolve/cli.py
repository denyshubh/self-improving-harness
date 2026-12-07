"""``recon`` command line: bootstrap, run, evolve, compare, report and operate."""

import argparse
import difflib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from controlplane.metrics import compute_stats
from controlplane.registry import RegistryError
from evolve.config import Settings, load_settings
from evolve.models import ConfigError
from evolve.orchestrator import EvolutionOrchestrator, RunOutcome
from evolve.runner import BudgetExhausted, RolloutIncomplete, RolloutRequest
from evolve.services import bootstrap, open_controlplane, open_services, operator


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _outcome(outcome: RunOutcome) -> dict[str, Any]:
    state = outcome.state
    return {
        "run_id": outcome.run_id,
        "status": outcome.status,
        "round": state.get("round"),
        "current_parent": state.get("parent"),
        "promoted": state.get("promoted"),
        "stop_reason": state.get("stop_reason"),
        "search_tokens": state.get("search_tokens"),
        "pending_approval": outcome.pending,
    }


def cmd_init(settings: Settings, args: argparse.Namespace) -> int:
    _print(bootstrap(settings, args.dataset_seed))
    return 0


def cmd_run(settings: Settings, args: argparse.Namespace) -> int:
    with open_services(settings) as services:
        version = args.version or services.registry.default_version()
        assert version is not None
        seeds = tuple(range(args.seeds or settings.runner.n_seeds))
        batch = services.runner.run(
            RolloutRequest(
                run_id=args.run_id or "manual",
                purpose="manual",
                harness_version=version,
                split=args.split,
                seeds=seeds,
                model_role=args.role,
                case_ids=tuple(args.case) if args.case else None,
                use_cache=not args.no_cache,
            )
        )
        stats = compute_stats(batch.records)
        _print({"harness_version": version, "split": args.split, "model": services.models.name(args.role),
                "new_tokens": batch.new_tokens, "cached_rollouts": batch.cached, "run_invariant_problems": batch.invariant_problems,
                "stats": stats.model_dump(mode="json")})  # fmt: skip
    return 0


def cmd_evolve(settings: Settings, args: argparse.Namespace) -> int:
    with open_services(settings) as services:
        orchestrator = EvolutionOrchestrator(services)
        try:
            if args.action == "start":
                auto = f"auto:{args.approver}" if args.auto_approve else None
                if args.auto_approve and not args.approver:
                    raise ConfigError("--auto-approve needs --approver so the audit log names who authorised it")
                outcome = orchestrator.start(parent=args.parent, auto_approver=auto)
            elif args.action == "resume":
                outcome = orchestrator.resume(args.run_id)
            elif args.action in ("approve", "reject"):
                outcome = orchestrator.decide(args.run_id, args.action, args.approver or operator(), args.comment)
            elif args.action == "close":
                outcome = orchestrator.close_run(args.run_id, args.approver or operator(), args.comment)
            else:
                outcome = orchestrator.status(args.run_id)
        finally:
            orchestrator.close()
        _print(_outcome(outcome))
    return 0


def cmd_experiment(settings: Settings, args: argparse.Namespace) -> int:
    from evolve.experiment import run_experiment

    with open_services(settings) as services:
        report = run_experiment(services, approver=args.approver, skip_baselines=args.skip_baselines)
    print(Path(report["report_dir"], "report.md").read_text(encoding="utf-8"))
    print(f"Report written to {report['report_dir']}")
    return 0


def cmd_registry(settings: Settings, args: argparse.Namespace) -> int:
    plane = open_controlplane(settings)
    if args.action == "list":
        _print(
            [
                {
                    "version": v.version_id,
                    "parent": v.parent_id,
                    "module": v.module,
                    "status": v.status,
                    "default": v.is_default,
                    "approver": v.approver,
                    "created_by": v.created_by,
                }
                for v in plane.registry.versions()
            ]
        )
    elif args.action == "export":
        text = json.dumps(plane.registry.export(), indent=2, sort_keys=True)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"lineage written to {args.output}")
        else:
            print(text)
    elif args.action == "rollback":
        plane.registry.rollback(args.version, args.approver or operator(), args.reason)
        _print({"default_version": plane.registry.default_version()})
    elif args.action == "diff":
        a, b = plane.harnesses.get(args.version), plane.harnesses.get(args.other)
        for filename in sorted(a.sources):
            sys.stdout.writelines(
                line + "\n"
                for line in difflib.unified_diff(
                    a.sources[filename].splitlines(),
                    b.sources[filename].splitlines(),
                    f"{a.version_id}/{filename}",
                    f"{b.version_id}/{filename}",
                    lineterm="",
                )
            )
    return 0


def cmd_verify_chain(settings: Settings, args: argparse.Namespace) -> int:
    plane = open_controlplane(settings)
    traces, registry = plane.traces.verify(), plane.registry.verify()
    _print({"traces": traces.__dict__, "registry": registry.__dict__})
    return 0 if traces.ok and registry.ok else 1


def cmd_export_traces(settings: Settings, args: argparse.Namespace) -> int:
    rows = open_controlplane(settings).traces.export_parquet(Path(args.output))
    print(f"{rows} rollouts written to {args.output}")
    return 0


def cmd_console(settings: Settings, args: argparse.Namespace) -> int:
    import uvicorn

    from console.app import create_app

    print(f"console: http://{settings.console.host}:{settings.console.port}  live 3D view: /live", file=sys.stderr)
    uvicorn.run(create_app(settings), host=settings.console.host, port=settings.console.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recon", description="Self-improving reconciliation agent")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--live", action="store_true", help="also send OpenTelemetry spans to the console's live 3D view (/live)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="generate the synthetic dataset and register the seed harness")
    p.add_argument("--dataset-seed", type=int)
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("run", help="run a harness version over a split and print its scores")
    p.add_argument("--split", required=True)
    p.add_argument("--version")
    p.add_argument("--role", choices=("task", "transfer"), default="task")
    p.add_argument("--seeds", type=int)
    p.add_argument("--case", action="append", help="limit to a case ID (repeatable)")
    p.add_argument("--run-id")
    p.add_argument("--no-cache", action="store_true", help="re-run even if a cached rollout exists; the new result supersedes it")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("evolve", help="run or operate the evolution loop")
    p.add_argument("action", choices=("start", "resume", "approve", "reject", "close", "status"))
    p.add_argument("run_id", nargs="?")
    p.add_argument("--parent")
    p.add_argument("--approver")
    p.add_argument("--comment", default="")
    p.add_argument("--auto-approve", action="store_true", help="approve gate-passing candidates without pausing")
    p.set_defaults(func=cmd_evolve)

    p = sub.add_parser("experiment", help="run the full protocol and write the comparison report")
    p.add_argument("--approver", required=True, help="who authorises promotions made during this experiment")
    p.add_argument("--skip-baselines", action="store_true")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("registry", help="inspect or operate the harness registry")
    p.add_argument("action", choices=("list", "export", "rollback", "diff"))
    p.add_argument("version", nargs="?")
    p.add_argument("other", nargs="?")
    p.add_argument("--output")
    p.add_argument("--approver")
    p.add_argument("--reason", default="operator rollback")
    p.set_defaults(func=cmd_registry)

    p = sub.add_parser("verify-chain", help="check the trace store and registry hash chains")
    p.set_defaults(func=cmd_verify_chain)

    p = sub.add_parser("export-traces", help="export all rollouts to Parquet")
    p.add_argument("output")
    p.set_defaults(func=cmd_export_traces)

    p = sub.add_parser("console", help="serve the operator console")
    p.set_defaults(func=cmd_console)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv(find_dotenv(usecwd=True))  # puts ANTHROPIC_API_KEY in the environment; never logged
    try:
        if args.command == "evolve" and args.action != "start" and not args.run_id:
            raise ConfigError(f"`recon evolve {args.action}` needs a run ID")
        if args.command == "registry" and args.action in ("rollback", "diff") and not args.version:
            raise ConfigError(f"`recon registry {args.action}` needs a version")
        if args.command == "registry" and args.action == "diff" and not args.other:
            raise ConfigError("`recon registry diff` needs two versions")
        settings = load_settings()
        if args.live and not settings.telemetry.live_endpoint:
            console = f"http://{settings.console.host}:{settings.console.port}"
            settings = load_settings(telemetry={**settings.telemetry.model_dump(), "live_endpoint": console})
        return int(args.func(settings, args))
    except (ConfigError, RegistryError, BudgetExhausted, RolloutIncomplete, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
