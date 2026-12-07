import shutil
from pathlib import Path

import pytest

from evolve.config import Settings
from evolve.services import bootstrap
from harness_core.store import SEED_DIR, HarnessStore, load_directory
from recon_taskpack.generator import GeneratorConfig, generate_dataset
from recon_taskpack.pack import ReconTaskPack

# Tests pin their own small, fast dataset so they do not depend on the production
# difficulty settings, which are calibrated against live model runs.
TEST_GENERATOR = GeneratorConfig(captures_per_day=(8, 24), high_volume_captures=(45, 80), bank_noise_per_day=(0, 1), light_share=0.0)
TEST_PAGE_SIZE = 10


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see a real key and never talk to the network."""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "RECON_CONSOLE_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dataset")
    generate_dataset(root / "data", root / "verifier", TEST_GENERATOR)
    return root


@pytest.fixture(scope="session")
def pack(dataset: Path) -> ReconTaskPack:
    return ReconTaskPack(dataset / "data", dataset / "verifier", page_size=TEST_PAGE_SIZE)


@pytest.fixture
def seed_harness(tmp_path: Path):
    spec, sources = load_directory(SEED_DIR)
    return HarnessStore(tmp_path / "harnesses").put(spec, sources)


def make_settings(var: Path, **overrides) -> Settings:
    values = {
        "paths": {"var_dir": var},
        "taskpack": {"page_size": TEST_PAGE_SIZE},
        "models": {"provider": "simulated", "task": "sim-task", "transfer": "sim-transfer", "optimizer": "sim-optimizer"},
        "runner": {"concurrency": 4, "n_seeds": 2, "backoff_base_s": 0.01, "backoff_max_s": 0.02, "max_infra_retries": 2},
        "evolution": {"diagnoser": "heuristic", "max_rounds": 4, "scheduler": "largest"},
        # The simulated analyst's token costs are not calibrated against a real model, so
        # tests allow some cost growth; the 1.0 default is pinned in its own test.
        "gate": {"max_mean_tokens_per_case": 80_000, "max_tokens_ratio_to_seed": 1.5},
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
