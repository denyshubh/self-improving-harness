"""The reconciliation task pack: the one object the generic loop needs for this use case."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from harness_core.taskpack import Case, SplitRoles, SubmissionSink, VerifierClient
from recon_taskpack.prompts import SYSTEM_PROMPT, case_prompt
from recon_taskpack.simulation import PROFILES, SimulatedAnalyst
from recon_taskpack.store import DATA_FILENAME, LABELS_FILENAME, ReadOnlyStore
from recon_taskpack.tools import SUBMIT_TOOL, build_tools
from recon_taskpack.verifier.client import SubprocessVerifier

# Any record, case, merchant or plan identifier in a patch is a task-specific hack (FR-20).
BLOCKED_PATTERNS = (r"\b(?:LED|STL|BNK|CASE|MER|PLAN)-\d{3,}\b",)
ESCALATION_CATEGORIES = ["unexplained_variance"]
CALCULATOR_TOOL = "calculate"


class ReconTaskPack:
    name = "recon"
    submit_tool_name = SUBMIT_TOOL
    blocked_patterns = BLOCKED_PATTERNS
    split_roles = SplitRoles(dev="dev", validation="validation", test=("test_id", "test_ood"), primary_test="test_id")
    split_titles: ClassVar[dict[str, str]] = {"test_id": "In-distribution test", "test_ood": "Out-of-distribution test"}
    # Plain-language names for this pack's failure reasons, for the live view (optional member).
    failure_titles: ClassVar[dict[str, str]] = {
        "wrongful_escalation": "Gave up too early",
        "wrongful_force_match": "Forced a wrong match",
        "extra_id": "One match too many",
        "missing_id": "Left an item out",
        "amount_off": "Wrong amount",
        "equation_mismatch": "Numbers did not add up",
        "wrong_category": "Wrong category",
        "wrong_currency": "Wrong currency",
    }
    # Reported, not gated: an evolved harness that resolves more cases may submit more
    # often, so a higher rate of unverified submissions is not by itself a regression.
    guarded_flags: tuple[str, ...] = ()

    def __init__(self, data_dir: Path, labels_dir: Path, page_size: int = 5) -> None:
        self._data_path = Path(data_dir) / DATA_FILENAME
        # The pack only passes this path to the verifier process; it never opens the file.
        self._labels_path = Path(labels_dir) / LABELS_FILENAME
        self._store = ReadOnlyStore(self._data_path, page_size=page_size)

    @staticmethod
    def ensure_dataset(data_dir: Path, labels_dir: Path, seed: int | None = None) -> bool:
        """Generate the synthetic dataset if it does not exist yet. Returns whether it was created."""
        from recon_taskpack.generator import GeneratorConfig, generate_dataset

        if (Path(data_dir) / DATA_FILENAME).exists():
            return False
        generate_dataset(data_dir, labels_dir, GeneratorConfig(seed=seed) if seed is not None else GeneratorConfig())
        return True

    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def case_prompt(self, case: Case) -> str:
        return case_prompt(case.payload)

    def build_tools(self, case: Case, sink: SubmissionSink) -> Sequence[BaseTool]:
        return build_tools(self._store, sink)

    def split_names(self) -> Sequence[str]:
        return self._store.splits()

    def cases(self, split: str) -> Sequence[Case]:
        return [self._to_case(row) for row in self._store.cases(split)]

    def get_case(self, case_id: str) -> Case:
        row = self._store.case(case_id)
        if row is None:
            raise KeyError(case_id)
        return self._to_case(row)

    @staticmethod
    def _to_case(row: dict[str, Any]) -> Case:
        payload = {key: value for key, value in row.items() if key != "split"}
        return Case(case_id=row["case_id"], split=row["split"], payload=payload)

    def open_verifier(self) -> VerifierClient:
        return SubprocessVerifier(self._data_path, self._labels_path)

    def dataset_manifest(self) -> dict[str, Any]:
        return self._store.manifest()

    def blocked_literals(self, split: str) -> frozenset[str]:
        literals: set[str] = set()
        for row in self._store.cases(split):
            literals.update((row["case_id"], row["merchant_id"]))
            for key in ("expected_minor", "actual_minor", "observed_variance_minor"):
                if abs(row[key]) >= 1_000:
                    literals.add(str(abs(row[key])))
        return frozenset(literals)

    @staticmethod
    def process_flags(case: Case, submission: dict[str, Any] | None, events: Sequence[dict[str, Any]]) -> dict[str, bool]:
        """The reconciliation counterpart of the paper's "unverified exit": a resolution with
        an adjustment submitted without a single successful exact-arithmetic call (FR-3)."""
        resolves = submission is not None and list(submission.get("categories", [])) != ESCALATION_CATEGORIES
        calculated = any(
            e.get("type") == "tool" and e.get("name") == CALCULATOR_TOOL and e.get("status") not in ("error", "blocked") for e in events
        )
        return {"unverified_submission": resolves and not calculated}

    def simulated_model(self, role: str, seed: int) -> BaseChatModel:
        """Offline stand-in for the task model. See :mod:`recon_taskpack.simulation`."""
        return SimulatedAnalyst(store=self._store, seed=seed, quirks=PROFILES.get(role, PROFILES["task"]))
