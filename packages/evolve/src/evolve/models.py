"""Chat model factory. The only place a model client is constructed.

Claude Sonnet 5.5, Haiku 5.5 and Opus 5.5 reject non-default sampling parameters and
always think adaptively, so the only quality knob sent is ``output_config.effort``.
Refusals are surfaced as a ``refusal`` stop reason and scored as failures; no
server-side model fallback is configured, because a silent switch to another model
would corrupt per-model measurements (see ADR-0007).
"""

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import anthropic
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.language_models import BaseChatModel

from evolve.config import Settings
from harness_core.taskpack import TaskPack


class ConfigError(RuntimeError):
    """The system is misconfigured (bad credentials, unknown model, missing data)."""


@dataclass(frozen=True)
class ModelHandle:
    model: BaseChatModel
    name: str
    middleware: Sequence[AgentMiddleware] = ()
    # For telemetry (gen_ai.provider.name, gen_ai.request.model).
    provider: str = "anthropic"
    request_model: str = ""

    @property
    def model_id(self) -> str:
        return self.request_model or self.name


def load_taskpack_factory(settings: Settings) -> Any:
    module_name, _, attribute = settings.taskpack.factory.partition(":")
    try:
        return getattr(importlib.import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise ConfigError(f"cannot load task pack {settings.taskpack.factory!r}: {exc}") from exc


def load_taskpack(settings: Settings) -> TaskPack:
    factory = load_taskpack_factory(settings)
    try:
        return factory(settings.data_dir, settings.labels_dir, page_size=settings.taskpack.page_size)
    except FileNotFoundError as exc:
        raise ConfigError(f"{exc}. Run `recon init` first.") from exc


class ModelFactory:
    def __init__(self, settings: Settings, taskpack: TaskPack) -> None:
        self._settings = settings
        self._taskpack = taskpack
        self._cache: dict[tuple[str, int], ModelHandle] = {}

    @property
    def simulated(self) -> bool:
        return self._settings.models.provider == "simulated"

    def name(self, role: str) -> str:
        model_id = self._settings.models.model_id(role)
        return f"simulated:{model_id}" if self.simulated else model_id

    def get(self, role: str, seed: int = 0) -> ModelHandle:
        """Model for a role (``task``, ``transfer`` or ``optimizer``)."""
        key = (role, seed if self.simulated else 0)
        if key not in self._cache:
            self._cache[key] = self._build(role, seed)
        return self._cache[key]

    def _build(self, role: str, seed: int) -> ModelHandle:
        models = self._settings.models
        if self.simulated:
            if role == "optimizer":
                from evolve.simulation import SimulatedOptimizer

                return ModelHandle(SimulatedOptimizer(), self.name(role), provider="simulated", request_model=models.model_id(role))
            simulate: Any = getattr(self._taskpack, "simulated_model", None)
            if simulate is None:
                raise ConfigError(f"task pack {self._taskpack.name!r} has no simulated model")
            return ModelHandle(simulate(role, seed), self.name(role), provider="simulated", request_model=models.model_id(role))

        from langchain_anthropic import ChatAnthropic
        from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

        try:
            model = ChatAnthropic(
                model_name=models.model_id(role),
                max_tokens_to_sample=models.max_output_tokens,
                max_retries=models.sdk_max_retries,
                timeout=models.request_timeout_s,
                output_config={"effort": models.effort(role)},
                stop=None,
            )
        except Exception as exc:
            raise ConfigError(
                "could not create the Anthropic client. Export ANTHROPIC_API_KEY, or set RECON_MODELS__PROVIDER=simulated to run offline."
            ) from exc
        middleware = (AnthropicPromptCachingMiddleware(),) if models.prompt_caching else ()
        return ModelHandle(model, self.name(role), middleware, provider="anthropic", request_model=models.model_id(role))


def limited_middleware(max_model_calls: int, handle: ModelHandle) -> list[Any]:
    """Middleware for an optimizer agent: a hard cap on model calls, GenAI telemetry, plus the model's own."""
    from langchain.agents.middleware import ModelCallLimitMiddleware

    from harness_core.middleware import GenAITelemetryMiddleware

    return [
        ModelCallLimitMiddleware(run_limit=max_model_calls, exit_behavior="end"),
        GenAITelemetryMiddleware(provider=handle.provider, request_model=handle.model_id),
        *handle.middleware,
    ]


RETRYABLE_STATUS = frozenset({408, 409, 429, 529})


def is_infra_error(exc: BaseException) -> bool:
    """Rate limits, timeouts, connection failures and 5xx: retried, never scored (FR-25)."""
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code >= 500 or exc.status_code in RETRYABLE_STATUS
    return False


def is_config_error(exc: BaseException) -> bool:
    """Credential and model-name problems: fail the run instead of scoring cases as failures."""
    return isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError))


def is_request_error(exc: BaseException) -> bool:
    """A request the API rejected as malformed, e.g. a history a harness module broke."""
    return isinstance(exc, anthropic.APIStatusError) and exc.status_code in (400, 413, 422)
