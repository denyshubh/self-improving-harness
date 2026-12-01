"""Sandbox worker: loads the four harness modules and serves hook calls over stdio.

This file is run as a script by the host with ``python -I -S``, so it must import
nothing outside the standard library. One worker serves one episode. Defences, in
the order they apply:

* no site-packages (``-S``), no user environment (``-I``, empty ``env``);
* restricted builtins and an import allow-list for module code;
* resource limits (CPU, file size, open files, processes, address space);
* an audit hook that denies network, process, file-system and FFI events once the
  modules are loaded.

Python-level sandboxing is defence in depth, not a hard boundary; see ADR-0004.
"""

import builtins
import contextlib
import importlib
import json
import sys

PROTOCOL_VERSION = 1
MEMORY_LIMIT_CHARS = 64_000
RESULT_LIMIT_CHARS = 2_000_000
HOOKS = ("pre_turn", "pre_tool", "post_tool", "pre_stop")

_BLOCKED_BUILTINS = frozenset(
    {
        "__import__", "breakpoint", "compile", "delattr", "eval", "exec", "exit", "getattr",
        "globals", "help", "input", "locals", "memoryview", "open", "print", "quit", "setattr",
        "type", "vars", "copyright", "credits", "license",
    }
)  # fmt: skip

_DENIED_EVENT_PREFIXES = (
    "socket.", "subprocess.", "ctypes.", "shutil.", "tempfile.", "urllib.", "http.", "ftplib.",
    "smtplib.", "imaplib.", "poplib.", "nntplib.", "telnetlib.", "webbrowser.", "sqlite3.",
    "mmap.", "pty.", "glob.", "winreg.", "msvcrt.", "resource.", "syslog.", "fcntl.", "marshal.",
    "pickle.", "gc.", "code.", "cpython.", "signal.", "pathlib.", "os.",
)  # fmt: skip

_locked = False
_stdlib_roots: tuple[str, ...] = ()
_executed: dict[str, set[int]] = {}
_files: dict[str, str] = {}


def _audit(event: str, args: tuple) -> None:
    if not _locked:
        return
    if event == "open":
        path, mode = args[0], args[1]
        readonly = mode is None or (isinstance(mode, str) and not set(mode) & set("wax+"))
        if isinstance(path, str) and readonly and path.startswith(_stdlib_roots):
            return
        raise PermissionError("sandbox: file access is not allowed")
    if event.startswith(_DENIED_EVENT_PREFIXES):
        raise PermissionError(f"sandbox: {event} is not allowed")


def _tracer(frame, event, arg):
    name = _files.get(frame.f_code.co_filename)
    if name is None:
        return None
    lines = _executed[name]
    if frame.f_lineno > 0:
        lines.add(frame.f_lineno)

    def local(frame, event, arg):
        if event == "line":
            lines.add(frame.f_lineno)
        return local

    return local


def _apply_limits(limits: dict) -> None:
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return
    wanted = [
        ("RLIMIT_CPU", int(limits.get("cpu_seconds", 60))),
        ("RLIMIT_FSIZE", 0),
        ("RLIMIT_NOFILE", 32),
        ("RLIMIT_NPROC", 0),
        ("RLIMIT_AS", int(limits.get("memory_mb", 512)) * 1024 * 1024),
    ]
    for name, value in wanted:
        kind = getattr(resource, name, None)
        if kind is None:
            continue
        try:
            resource.setrlimit(kind, (value, value))
        except ValueError, OSError:
            continue  # not supported on this platform (e.g. RLIMIT_AS on macOS)


def _guarded_import(allowed: frozenset[str]):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in allowed:
            raise ImportError(f"sandbox: import of {name!r} is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    return guarded


def _load_modules(root: str, modules: dict[str, str], allowed: frozenset[str]):
    safe = {k: v for k, v in vars(builtins).items() if k not in _BLOCKED_BUILTINS}
    safe["__import__"] = _guarded_import(allowed)
    sources: dict[str, str] = {}
    for filename in modules.values():
        with open(f"{root}/{filename}", encoding="utf-8") as handle:
            sources[filename] = handle.read()
    return safe, sources


def _exec_modules(safe: dict, sources: dict[str, str], modules: dict[str, str]):
    loaded: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for module, filename in modules.items():
        virtual = f"<harness>/{filename}"
        _files[virtual] = filename
        _executed[filename] = set()
        namespace = {"__builtins__": dict(safe), "__name__": f"harness_{module}"}
        try:
            exec(compile(sources[filename], virtual, "exec"), namespace)  # noqa: S102
            loaded[module] = namespace
        except BaseException as exc:  # noqa: BLE001 - report every load failure to the host
            errors[module] = f"{type(exc).__name__}: {exc}"[:500]
            loaded[module] = {}
    return loaded, errors


def _drain_lines() -> dict[str, list[int]]:
    out = {}
    for name, lines in _executed.items():
        if lines:
            out[name] = sorted(lines)
            lines.clear()
    return out


def _call(loaded: dict, memory: dict, request: dict) -> dict:
    module, hook = request.get("module"), request.get("hook")
    func = loaded.get(module, {}).get(hook) if hook in HOOKS else None
    if not callable(func):
        return {"ok": False, "error": f"{module}.{hook} is not defined"}
    args = list(request.get("args") or [])
    if not args or not isinstance(args[0], dict):
        return {"ok": False, "error": "first argument must be the state dict"}
    args[0]["memory"] = memory.setdefault(module, {})
    try:
        result = func(*args)
        encoded = json.dumps(result)
        if len(encoded) > RESULT_LIMIT_CHARS:
            return {"ok": False, "error": "hook result is too large"}
        if len(json.dumps(memory[module])) > MEMORY_LIMIT_CHARS:
            memory[module] = {}
            return {"ok": False, "error": "module memory exceeded its size cap and was reset"}
    except BaseException as exc:  # noqa: BLE001 - module code is untrusted; never let it kill the loop
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return {"ok": False, "error": f"{type(exc).__name__} raised by hook"}
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
    return {"ok": True, "result": json.loads(encoded)}


def main() -> int:
    global _locked, _stdlib_roots
    root = sys.argv[1]
    config = json.loads(sys.argv[2])
    modules: dict[str, str] = config["modules"]
    allowed = frozenset(config["allowed_imports"])

    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sink = open("/dev/null", "w", encoding="utf-8")  # noqa: SIM115 - lives for the process
    sys.stdout = sys.stderr = sink

    for name in sorted(allowed):
        with contextlib.suppress(ImportError):
            importlib.import_module(name)
    safe, sources = _load_modules(root, modules, allowed)
    _stdlib_roots = tuple({p for p in (sys.base_prefix, sys.prefix, sys.exec_prefix) if p})
    _apply_limits(config.get("limits", {}))
    sys.addaudithook(_audit)
    _locked = True
    sys.settrace(_tracer)
    loaded, load_errors = _exec_modules(safe, sources, modules)

    def send(payload: dict) -> None:
        stdout.write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
        stdout.flush()

    send(
        {
            "ready": True,
            "protocol": PROTOCOL_VERSION,
            "hooks": {m: [h for h in HOOKS if callable(ns.get(h))] for m, ns in loaded.items()},
            "load_errors": load_errors,
            "lines": _drain_lines(),
        }
    )
    memory: dict[str, dict] = {}
    for raw in stdin:
        try:
            request = json.loads(raw)
        except ValueError:
            send({"id": None, "ok": False, "error": "malformed request"})
            continue
        if request.get("op") == "close":
            send({"id": request.get("id"), "ok": True, "lines": _drain_lines()})
            break
        response = _call(loaded, memory, request)
        response["id"] = request.get("id")
        response["lines"] = _drain_lines()
        send(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
