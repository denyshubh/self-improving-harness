"""Host side of the sandbox: starts the worker process and makes time-boxed hook calls."""

import contextlib
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness_core.contract import ExecutedLines

WORKER_PATH = Path(__file__).with_name("worker.py")
MAX_LINE_BYTES = 4_000_000
_EOF = object()


class SandboxError(RuntimeError):
    """The sandbox process is unusable (crashed, timed out or broke protocol)."""


@dataclass(frozen=True)
class HookReply:
    ok: bool
    result: Any = None
    error: str | None = None


class SandboxProcess:
    """One locked-down worker process serving the hooks of one harness for one episode."""

    def __init__(
        self,
        harness_dir: Path,
        modules: dict[str, str],
        allowed_imports: tuple[str, ...],
        *,
        hook_timeout_s: float,
        startup_timeout_s: float = 20.0,
        cpu_seconds: int = 60,
        memory_mb: int = 512,
    ) -> None:
        self._harness_dir = Path(harness_dir)
        self._config = {
            "modules": modules,
            "allowed_imports": list(allowed_imports),
            "limits": {"cpu_seconds": cpu_seconds, "memory_mb": memory_mb},
        }
        self._hook_timeout_s = hook_timeout_s
        self._startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._replies: queue.Queue[Any] = queue.Queue()
        self._lock = threading.Lock()
        self._next_id = 0
        self._workdir: str | None = None
        self.hooks: dict[str, tuple[str, ...]] = {}
        self.load_errors: dict[str, str] = {}
        self.executed = ExecutedLines()
        self.dead_reason: str | None = None

    def start(self) -> None:
        self._workdir = tempfile.mkdtemp(prefix="harness-sandbox-")
        self._proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            [
                sys.executable,
                "-I",
                "-S",
                "-X",
                "utf8",
                str(WORKER_PATH),
                str(self._harness_dir),
                json.dumps(self._config),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=self._workdir,
            env={"PYTHONHASHSEED": "0"},
            start_new_session=True,
        )
        threading.Thread(target=self._pump, args=(self._proc,), daemon=True).start()
        ready = self._read(self._startup_timeout_s)
        if not ready.get("ready"):
            self._kill("worker did not start cleanly")
            raise SandboxError(self.dead_reason or "worker did not start")
        self.hooks = {module: tuple(hooks) for module, hooks in ready.get("hooks", {}).items()}
        self.load_errors = dict(ready.get("load_errors", {}))
        self.executed.merge(ready.get("lines"))

    def _pump(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline(MAX_LINE_BYTES + 1)
                if not line:
                    break
                self._replies.put(line)
        except OSError, ValueError:
            pass
        self._replies.put(_EOF)

    def _read(self, timeout: float) -> dict[str, Any]:
        try:
            line = self._replies.get(timeout=timeout)
        except queue.Empty:
            self._kill(f"hook timed out after {timeout:g}s")
            raise SandboxError(self.dead_reason or "timeout") from None
        if line is _EOF:
            self._kill("worker exited unexpectedly")
            raise SandboxError(self.dead_reason or "worker exited")
        if len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
            self._kill("worker reply exceeded the size limit")
            raise SandboxError(self.dead_reason or "oversized reply")
        try:
            reply = json.loads(line)
        except ValueError:
            self._kill("worker sent a malformed reply")
            raise SandboxError(self.dead_reason or "malformed reply") from None
        if not isinstance(reply, dict):
            self._kill("worker sent a malformed reply")
            raise SandboxError(self.dead_reason or "malformed reply")
        return reply

    def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self.dead_reason:
            raise SandboxError(self.dead_reason or "sandbox is not running")
        try:
            self._proc.stdin.write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
            self._proc.stdin.flush()
        except OSError, ValueError:
            self._kill("worker pipe closed")
            raise SandboxError(self.dead_reason or "pipe closed") from None

    def call(self, module: str, hook: str, args: list[Any]) -> HookReply:
        """Call one hook. Raises :class:`SandboxError` if the worker is or becomes unusable."""
        with self._lock:
            self._next_id += 1
            request_id = self._next_id
            self._send({"id": request_id, "module": module, "hook": hook, "args": args})
            reply = self._read(self._hook_timeout_s)
            if reply.get("id") != request_id:
                self._kill("worker replied out of order")
                raise SandboxError(self.dead_reason or "out of order")
            self.executed.merge(reply.get("lines"))
            if reply.get("ok"):
                return HookReply(ok=True, result=reply.get("result"))
            return HookReply(ok=False, error=str(reply.get("error", "unknown error")))

    def _kill(self, reason: str) -> None:
        if self.dead_reason is None:
            self.dead_reason = reason
        if self._proc is not None and self._proc.poll() is None:
            with contextlib.suppress(OSError):
                self._proc.kill()

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and self.dead_reason is None:
                try:
                    self._send({"op": "close", "id": 0})
                    self.executed.merge(self._read(self._hook_timeout_s).get("lines"))
                except SandboxError:
                    pass
            if proc is not None:
                if proc.poll() is None:
                    with contextlib.suppress(OSError):
                        proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=5)
                for stream in (proc.stdin, proc.stdout):
                    if stream is not None:
                        with contextlib.suppress(OSError):
                            stream.close()
            self._proc = None
            if self._workdir:
                shutil.rmtree(self._workdir, ignore_errors=True)
                self._workdir = None
