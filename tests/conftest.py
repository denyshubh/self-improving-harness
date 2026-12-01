import shutil
from pathlib import Path

import pytest

from evolve.config import Settings
from evolve.services import bootstrap
from harness_core.store import SEED_DIR, HarnessStore, load_directory
from recon_taskpack.generator import generate_dataset
from recon_taskpack.pack import ReconTaskPack


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see a real key and never talk to the network."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "RECON_CONSOLE_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dataset")
    generate_dataset(root / "data", root / "verifier")
    return root


@pytest.fixture(scope="session")
def pack(dataset: Path) -> ReconTaskPack:
    return ReconTaskPack(dataset / "data", dataset / "verifier")


@pytest.fixture
def seed_harness(tmp_path: Path):
    spec, sources = load_directory(SEED_DIR)
    return HarnessStore(tmp_path / "harnesses").put(spec, sources)


def make_settings(var: Path, **overrides) -> Settings:
    values = {
        "paths": {"var_dir": var},
        "models": {"provider": "simulated", "task": "sim-task", "transfer": "sim-transfer", "optimizer": "sim-optimizer"},
        "runner": {"concurrency": 4, "n_seeds": 2, "backoff_base_s": 0.01, "backoff_max_s": 0.02, "max_infra_retries": 2},
        "evolution": {"diagnoser": "heuristic", "max_rounds": 4, "scheduler": "largest"},
        "gate": {"max_mean_tokens_per_case": 80_000},
    }
    for key, value in overrides.items():
        values[key] = {**values.get(key, {}), **value}
    return Settings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path, dataset: Path) -> Settings:
    """A fresh var directory with the shared dataset copied in and the seed registered."""
    var = tmp_path / "var"
    shutil.copytree(dataset / "data", var / "data")
    shutil.copytree(dataset / "verifier", var / "verifier")
    configured = make_settings(var)
    bootstrap(configured)
    return configured
