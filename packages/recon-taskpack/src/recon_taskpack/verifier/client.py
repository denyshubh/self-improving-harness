"""Client for the verifier service. Holds a pipe to the verifier process, never the labels."""

import contextlib
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from harness_core.taskpack import Verdict


class VerifierUnavailable(RuntimeError):
    """The verifier process failed; scores cannot be trusted until it is restarted."""


class SubprocessVerifier:
    def __init__(self, data_path: Path, labels_path: Path) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            [
                sys.executable,
                "-m",
                "recon_taskpack.verifier.service",
                "--data",
                str(data_path),
                "--labels",
                str(labels_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self._call({"op": "ping"})

    def _call(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.stdin is None or proc.stdout is None or proc.poll() is not None:
                raise VerifierUnavailable("verifier process is not running")
            try:
                proc.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except OSError as exc:
                raise VerifierUnavailable(f"verifier pipe failed: {exc}") from exc
            if not line:
                raise VerifierUnavailable("verifier process exited")
            response = json.loads(line)
        if not response.get("ok"):
            raise VerifierUnavailable(f"verifier error: {response.get('error')}")
        return response

    def verify(self, case_id: str, submission: dict[str, Any] | None, stop_reason: str) -> Verdict:
        response = self._call({"op": "verify", "case_id": case_id, "submission": submission, "stop_reason": stop_reason})
        return Verdict.model_validate(response["verdict"])

    def run_invariants(self, submissions: dict[str, dict[str, Any] | None]) -> list[str]:
        return list(self._call({"op": "run_invariants", "submissions": submissions})["problems"])

    def close(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
