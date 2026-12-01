"""Content-addressed store of harness versions (F5).

Each version is a directory ``<root>/<version_id>/`` holding ``harness.json`` and the
four module files. The version ID is a hash of that content, so a version can never be
edited in place: any change yields a new ID, and a tampered directory fails to load.
"""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from harness_core.spec import SPEC_FILENAME, HarnessSpec, content_hash
from harness_core.static_checks import CheckIssue, check_module_source


class HarnessIntegrityError(RuntimeError):
    """A stored harness does not match its content address."""


class HarnessRejected(ValueError):
    """A harness failed static checks and was not stored."""

    def __init__(self, issues: dict[str, list[CheckIssue]]) -> None:
        self.issues = issues
        summary = "; ".join(f"{name}: {issue}" for name, found in issues.items() for issue in found)
        super().__init__(summary)


@dataclass(frozen=True)
class LoadedHarness:
    version_id: str
    spec: HarnessSpec
    path: Path
    sources: dict[str, str]

    def source_of(self, module: str) -> str:
        return self.sources[self.spec.modules[module]]


def check_sources(spec: HarnessSpec, sources: dict[str, str]) -> dict[str, list[CheckIssue]]:
    """Run static checks on every module file; returns only files with issues."""
    issues: dict[str, list[CheckIssue]] = {}
    for filename in spec.modules.values():
        if filename not in sources:
            issues[filename] = [CheckIssue("missing", "module file is missing")]
            continue
        found = check_module_source(sources[filename], spec.allowed_imports)
        if found:
            issues[filename] = found
    return issues


class HarnessStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def put(self, spec: HarnessSpec, sources: dict[str, str]) -> LoadedHarness:
        """Validate and store a harness. Idempotent: identical content returns the same ID."""
        sources = {name: sources[name] for name in spec.modules.values() if name in sources}
        issues = check_sources(spec, sources)
        if issues:
            raise HarnessRejected(issues)
        version_id = content_hash(spec, sources)
        final = self.root / version_id
        if not final.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=self.root))
            try:
                (staging / SPEC_FILENAME).write_text(
                    json.dumps(spec.model_dump(mode="json"), indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
                for name, text in sources.items():
                    (staging / name).write_text(text, encoding="utf-8")
                for child in staging.iterdir():
                    child.chmod(0o444)
                try:
                    os.rename(staging, final)
                except OSError:
                    if not final.exists():
                        raise
            finally:
                if staging.exists():
                    for child in staging.iterdir():
                        child.chmod(0o644)
                        child.unlink()
                    staging.rmdir()
        return self.get(version_id)

    def get(self, version_id: str) -> LoadedHarness:
        """Load a version by ID, verifying its content address (FR-7)."""
        if not version_id.startswith("h") or not version_id[1:].isalnum():
            raise KeyError(f"malformed harness version id {version_id!r}")
        path = self.root / version_id
        if not path.is_dir():
            raise KeyError(f"unknown harness version {version_id!r}")
        spec = HarnessSpec.model_validate_json((path / SPEC_FILENAME).read_text(encoding="utf-8"))
        sources = {name: (path / name).read_text(encoding="utf-8") for name in spec.modules.values()}
        actual = content_hash(spec, sources)
        if actual != version_id:
            raise HarnessIntegrityError(f"harness {version_id} content hashes to {actual}; it was modified")
        return LoadedHarness(version_id=version_id, spec=spec, path=path, sources=sources)

    def list_ids(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("."))


def load_directory(path: Path) -> tuple[HarnessSpec, dict[str, str]]:
    """Read an unregistered harness directory (for example the packaged seed)."""
    path = Path(path)
    spec = HarnessSpec.model_validate_json((path / SPEC_FILENAME).read_text(encoding="utf-8"))
    sources = {name: (path / name).read_text(encoding="utf-8") for name in spec.modules.values()}
    return spec, sources


SEED_DIR = Path(__file__).with_name("seed")
