"""Wires the trust zones together for one process, and bootstraps a fresh checkout."""

import getpass
import hashlib
import importlib.metadata
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from controlplane.registry import Registry
from controlplane.traces import TraceStore
from evolve.config import Settings
from evolve.models import ConfigError, ModelFactory, load_taskpack, load_taskpack_factory
from evolve.runner import RolloutRunner
from harness_core.store import SEED_DIR, HarnessStore, load_directory
from harness_core.taskpack import TaskPack, VerifierClient, split_roles
from harness_core.telemetry import ATTR_TASKPACK, configure_telemetry, live_span_processor

log = logging.getLogger(__name__)

BOOTSTRAP_ACTOR = "bootstrap"


@dataclass
class ControlPlane:
    """Read/write handles on the control plane only. The console uses exactly this."""

    settings: Settings
    harnesses: HarnessStore
    traces: TraceStore
    registry: Registry


@dataclass
class Services(ControlPlane):
    taskpack: TaskPack
    models: ModelFactory
    verifier: VerifierClient
    runner: RolloutRunner


def open_controlplane(settings: Settings) -> ControlPlane:
    return ControlPlane(
        settings=settings,
        harnesses=HarnessStore(settings.harness_dir),
        traces=TraceStore(settings.traces_db),
        registry=Registry(settings.registry_db),
    )


@contextmanager
def open_services(settings: Settings) -> Iterator[Services]:
    """Open everything a run needs; starts the verifier process and stops it on exit."""
    plane = open_controlplane(settings)
    if plane.registry.default_version() is None:
        raise ConfigError("no default harness is registered. Run `recon init` first.")
    taskpack = load_taskpack(settings)
    check_taskpack(taskpack)
    telemetry = settings.telemetry
    configure_telemetry(
        service_name=telemetry.service_name,
        exporter=telemetry.exporter,
        extra_processors=[live_span_processor(telemetry.live_endpoint)] if telemetry.live_endpoint else (),
        resource_attributes={ATTR_TASKPACK: taskpack.name},
        metric_export_interval_s=telemetry.metric_export_interval_s,
    )
    models = ModelFactory(settings, taskpack)
    verifier = taskpack.open_verifier()
    try:
        runner = RolloutRunner(
            settings=settings,
            taskpack=taskpack,
            harness_store=plane.harnesses,
            trace_store=plane.traces,
            verifier=verifier,
            models=models,
        )
        yield Services(
            settings=settings,
            harnesses=plane.harnesses,
            traces=plane.traces,
            registry=plane.registry,
            taskpack=taskpack,
            models=models,
            verifier=verifier,
            runner=runner,
        )
    finally:
        verifier.close()


def bootstrap(settings: Settings, dataset_seed: int | None = None) -> dict[str, Any]:
    """Create the dataset (if missing) and register the seed harness as the first default."""
    ensure = getattr(load_taskpack_factory(settings), "ensure_dataset", None)
    created = bool(ensure(settings.data_dir, settings.labels_dir, dataset_seed)) if ensure else False
    plane = open_controlplane(settings)
    taskpack = load_taskpack(settings)
    check_taskpack(taskpack)
    spec, sources = load_directory(Path(getattr(taskpack, "seed_dir", None) or SEED_DIR))
    seed = plane.harnesses.put(spec, sources)
    plane.registry.register_version(seed.version_id, parent_id=None, module=None, diff="", diagnosis=None, actor=BOOTSTRAP_ACTOR)
    if plane.registry.default_version() is None:
        plane.registry.promote(seed.version_id, BOOTSTRAP_ACTOR, {"note": "seed harness registered at bootstrap"})
    manifest = taskpack.dataset_manifest()
    return {
        "dataset_created": created,
        "dataset": manifest,
        "seed_version": seed.version_id,
        "default_version": plane.registry.default_version(),
    }


def check_taskpack(taskpack: TaskPack) -> None:
    """Refuse a task pack whose split roles do not match its splits, before anything is spent."""
    problems = split_roles(taskpack).check(list(taskpack.split_names()))
    if problems:
        raise ConfigError(f"task pack {taskpack.name!r} is misconfigured: {'; '.join(problems)}")


def lockfile_hash(start: Path | None = None) -> str | None:
    """SHA-256 of ``uv.lock``, recorded with every run (NFR-11)."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        lock = folder / "uv.lock"
        if lock.is_file():
            return hashlib.sha256(lock.read_bytes()).hexdigest()
    return None


def run_metadata(services: Services, harness_version: str) -> dict[str, Any]:
    """What a rerun needs to reproduce a run: data, harness, models, sampling, dependencies."""
    models = services.settings.models
    return {
        "dataset": services.taskpack.dataset_manifest(),
        "harness_version": harness_version,
        "provider": models.provider,
        "models": {role: services.models.name(role) for role in ("task", "transfer", "optimizer")},
        "sampling": {role: models.sampling(role) for role in ("task", "transfer", "optimizer")},
        "n_seeds": services.settings.runner.n_seeds,
        "runtime_budgets": services.settings.runtime.model_dump(),
        "uv_lock_sha256": lockfile_hash(),
        "packages": {name: importlib.metadata.version(name) for name in ("langchain", "langchain-anthropic", "langgraph")},
        "trace_head": services.traces.head(),
        "registry_head": services.registry.head(),
    }


def operator() -> str:
    """Local operator identity for audit records made from the CLI."""
    try:
        return f"cli:{getpass.getuser()}"
    except KeyError, OSError:
        return "cli:unknown"
