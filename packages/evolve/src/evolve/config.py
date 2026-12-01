"""Typed configuration. Model IDs and every budget live here, never in code.

Values come from, in rising priority: ``config/default.toml`` (or the file named by
``RECON_CONFIG``), a git-ignored ``.env`` file, then ``RECON_*`` environment variables
(nested keys use ``__``, e.g. ``RECON_MODELS__PROVIDER=simulated``). The Anthropic API
key is read only from the environment by the SDK and is never stored in settings
(NFR-6).
"""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_Section):
    var_dir: Path = Path("var")


class TaskPackConfig(_Section):
    factory: str = "recon_taskpack.pack:ReconTaskPack"
    page_size: int = Field(default=10, ge=1, le=50)


class ModelsConfig(_Section):
    provider: Literal["anthropic", "simulated"] = "anthropic"
    task: str
    transfer: str
    optimizer: str
    task_effort: Effort = "medium"
    transfer_effort: Effort = "medium"
    optimizer_effort: Effort = "high"
    max_output_tokens: int = Field(default=16_000, ge=256)
    request_timeout_s: float = Field(default=600.0, gt=0)
    sdk_max_retries: int = Field(default=2, ge=0)
    prompt_caching: bool = True

    def model_id(self, role: str) -> str:
        return {"task": self.task, "transfer": self.transfer, "optimizer": self.optimizer}[role]

    def effort(self, role: str) -> Effort:
        efforts: dict[str, Effort] = {"task": self.task_effort, "transfer": self.transfer_effort, "optimizer": self.optimizer_effort}
        return efforts[role]

    def sampling(self, role: str) -> dict[str, object]:
        """Sampling settings recorded with every run (NFR-11)."""
        return {"effort": self.effort(role), "thinking": "adaptive", "max_output_tokens": self.max_output_tokens}


class RuntimeConfig(_Section):
    max_turns: int = Field(default=30, ge=1)
    max_tokens_per_case: int = Field(default=400_000, ge=1_000)


class RunnerConfig(_Section):
    concurrency: int = Field(default=4, ge=1, le=64)
    n_seeds: int = Field(default=3, ge=1)
    max_infra_retries: int = Field(default=4, ge=0)
    backoff_base_s: float = Field(default=2.0, gt=0)
    backoff_max_s: float = Field(default=60.0, gt=0)
    max_tokens_per_batch: int = Field(default=30_000_000, ge=1_000)


class EvolutionConfig(_Section):
    max_rounds: int = Field(default=8, ge=1)
    search_token_budget: int = Field(default=120_000_000, ge=1_000)
    diff_budget_start: int = Field(default=60, ge=1)
    diff_budget_decay: float = Field(default=0.8, gt=0, le=1)
    diff_budget_min: int = Field(default=15, ge=1)
    max_clusters: int = Field(default=5, ge=1, le=5)
    proposer_attempts: int = Field(default=2, ge=1)
    proposer_max_model_calls: int = Field(default=30, ge=2)
    diagnoser: Literal["llm", "heuristic"] = "llm"
    scheduler: Literal["bandit", "largest"] = "bandit"
    best_of_n_max: int = Field(default=5, ge=1)


class GateConfig(_Section):
    max_mean_tokens_per_case: int = Field(default=80_000, ge=1)
    min_improvement: float = Field(default=0.0, ge=0, le=1)


class TelemetryConfig(_Section):
    exporter: Literal["none", "console"] = "none"


class ConsoleConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(default=8321, ge=1, le=65_535)


def _default_config_path() -> Path:
    override = os.environ.get("RECON_CONFIG")
    if override:
        return Path(override)
    here = Path.cwd()
    for folder in (here, *here.parents):
        candidate = folder / "config" / "default.toml"
        if candidate.is_file():
            return candidate
    return here / "config" / "default.toml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECON_", env_nested_delimiter="__", env_file=".env", extra="ignore", frozen=True)

    paths: PathsConfig = PathsConfig()
    taskpack: TaskPackConfig = TaskPackConfig()
    models: ModelsConfig
    runtime: RuntimeConfig = RuntimeConfig()
    runner: RunnerConfig = RunnerConfig()
    evolution: EvolutionConfig = EvolutionConfig()
    gate: GateConfig = GateConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    console: ConsoleConfig = ConsoleConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        toml = TomlConfigSettingsSource(settings_cls, toml_file=_default_config_path())
        return (init_settings, env_settings, dotenv_settings, toml)

    # Derived locations. Each trust zone has its own directory (NFR-1).
    @property
    def var(self) -> Path:
        return self.paths.var_dir.resolve()

    @property
    def data_dir(self) -> Path:
        return self.var / "data"

    @property
    def labels_dir(self) -> Path:
        return self.var / "verifier"

    @property
    def harness_dir(self) -> Path:
        return self.var / "harnesses"

    @property
    def traces_db(self) -> Path:
        return self.var / "controlplane" / "traces.sqlite"

    @property
    def registry_db(self) -> Path:
        return self.var / "controlplane" / "registry.sqlite"

    @property
    def checkpoints_db(self) -> Path:
        return self.var / "evolve" / "checkpoints.sqlite"

    @property
    def reports_dir(self) -> Path:
        return self.var / "reports"


def load_settings(**overrides: object) -> Settings:
    return Settings(**overrides)  # type: ignore[arg-type]
