"""The ``recon`` command line, end to end against the offline test doubles."""

import json
from pathlib import Path

import pytest

from evolve.cli import main

REPO = Path(__file__).parents[1]


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # no .env here, so no real key can be loaded
    monkeypatch.setenv("RECON_CONFIG", str(REPO / "config" / "default.toml"))
    monkeypatch.setenv("RECON_PATHS__VAR_DIR", str(tmp_path / "var"))
    monkeypatch.setenv("RECON_MODELS__PROVIDER", "simulated")
    monkeypatch.setenv("RECON_EVOLUTION__DIAGNOSER", "heuristic")
    monkeypatch.setenv("RECON_EVOLUTION__MAX_ROUNDS", "1")
    monkeypatch.setenv("RECON_EVOLUTION__SCHEDULER", "largest")  # the default bandit samples at random; these tests assert one patch
    monkeypatch.setenv("RECON_RUNNER__N_SEEDS", "1")
    monkeypatch.setenv("RECON_TASKPACK__PAGE_SIZE", "50")  # short lookups keep the simulated loop fast
    # The simulated analyst's costs are uncalibrated; the strict 1.0 default has its own test.
    monkeypatch.setenv("RECON_GATE__MAX_TOKENS_RATIO_TO_SEED", "1.5")
    return tmp_path


def _json(capsys: pytest.CaptureFixture[str]):
    return json.loads(capsys.readouterr().out)


def test_cli_requires_init_and_reports_errors_cleanly(cli_env: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["run", "--split", "dev"]) == 2
    assert "recon init" in capsys.readouterr().err
    assert main(["evolve", "status"]) == 2
    assert main(["registry", "diff", "hone"]) == 2


def test_cli_init_run_evolve_and_registry(cli_env: Path, capsys: pytest.CaptureFixture[str]):
    assert main(["init", "--dataset-seed", "5"]) == 0
    init = _json(capsys)
    seed = init["seed_version"]
    assert init["dataset_created"]
    assert init["default_version"] == seed
    assert init["dataset"]["seed"] == 5
    assert main(["init"]) == 0
    assert not _json(capsys)["dataset_created"], "init is idempotent"

    case_id = "CASE-0001"
    assert main(["run", "--split", "dev", "--case", case_id, "--seeds", "1"]) == 0
    run = _json(capsys)
    assert run["harness_version"] == seed
    assert run["stats"]["n_cases"] == 1
    assert run["model"].startswith("simulated:")

    assert main(["evolve", "start", "--auto-approve"]) == 2, "auto-approval must name who authorised it"
    capsys.readouterr()
    assert main(["evolve", "start"]) == 0
    started = _json(capsys)
    assert started["status"] == "awaiting_approval"
    run_id, candidate = started["run_id"], started["pending_approval"]["version"]
    assert main(["evolve", "status", run_id]) == 0
    assert _json(capsys)["pending_approval"]["version"] == candidate
    assert main(["evolve", "resume", run_id]) == 0
    assert _json(capsys)["status"] == "awaiting_approval", "resume does not skip the human decision"
    assert main(["evolve", "reject", run_id, "--approver", "test-approver", "--comment", "cli test"]) == 0
    assert _json(capsys)["status"] == "finished"

    assert main(["registry", "list"]) == 0
    listed = {v["version"]: v for v in _json(capsys)}
    assert listed[seed]["default"]
    assert listed[candidate]["status"] == "rejected"
    assert main(["registry", "diff", seed, candidate]) == 0
    assert "+MAX_NUDGES = 2" in capsys.readouterr().out
    assert main(["registry", "export", "--output", str(cli_env / "lineage.json")]) == 0
    capsys.readouterr()
    assert json.loads((cli_env / "lineage.json").read_text())["chain"]["ok"]
    assert main(["registry", "rollback", seed]) == 2, "cannot roll back to the current default"
    capsys.readouterr()
    assert main(["verify-chain"]) == 0
    assert _json(capsys)["registry"]["ok"]
    assert main(["export-traces", str(cli_env / "rollouts.parquet")]) == 0
    assert (cli_env / "rollouts.parquet").stat().st_size > 0
