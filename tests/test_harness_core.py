"""Contract, static checks, store, sandbox (red team) and the seed modules."""

import importlib.util
from pathlib import Path

import pytest

from harness_core import contract
from harness_core.sandbox.host import SandboxError, SandboxProcess
from harness_core.session import HarnessSession
from harness_core.spec import HarnessSpec, PrivilegeGrowthError, assert_no_privilege_growth, content_hash
from harness_core.static_checks import check_module_source, defined_hooks
from harness_core.store import SEED_DIR, HarnessIntegrityError, HarnessRejected, HarnessStore, load_directory

ALLOWED = ("re", "json", "math")
USER = {"role": "user", "content": "hi"}


def _state(turn: int = 0, messages=None) -> dict:
    return {"turn": turn, "max_turns": 30, "tokens_used": 0, "max_tokens": 1000, "case": {}, "messages": messages or [USER]}


def _seed_module(name: str):
    spec = importlib.util.spec_from_file_location(f"seed_{name}", SEED_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_matches_fr6_minimal_behaviour():
    control = _seed_module("control")
    assert control.TURN_LIMIT == 12
    assert control.pre_turn(_state(11)) is None
    assert control.pre_turn(_state(12)) == {"stop": "turn_limit"}
    assert _seed_module("context").pre_turn(_state()) is None
    action = _seed_module("action")
    assert action.pre_tool(_state(), {}) is None
    assert action.post_tool(_state(), {}, {}) is None
    assert _seed_module("verify").pre_stop(_state(), None) is None


def test_seed_spec_names_four_modules_and_passes_static_checks():
    spec, sources = load_directory(SEED_DIR)
    assert sorted(spec.modules) == sorted(contract.MODULE_NAMES)
    for filename, source in sources.items():
        assert check_module_source(source, spec.allowed_imports) == [], filename
    assert defined_hooks(sources["action.py"]) == ("pre_tool", "post_tool")


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("import os\n", "import"),
        ("from subprocess import run\n", "import"),
        ("def pre_turn(state):\n    return open('/etc/passwd').read()\n", "forbidden-name"),
        ("def pre_turn(state):\n    return eval('1')\n", "forbidden-name"),
        ("def pre_turn(state):\n    return ().__class__\n", "forbidden-attr"),
        ("def pre_turn(state):\n    return getattr(state, 'x')\n", "forbidden-name"),
        ("def helper(state):\n    return None\n", "contract"),
        ("def pre_turn(state, extra):\n    return None\n", "contract"),
        ("def pre_turn(*args):\n    return None\n", "contract"),
        ("async def pre_turn(state):\n    return None\n", "async"),
        ("x = 1\nfor i in range(3):\n    x += i\n", "top-level"),
        ("def pre_turn(state)\n", "syntax"),
        ("X = 1\ndef pre_turn(state):\n    global X\n    X = 2\n", "global"),
        ("# " + "x" * 30_000, "size"),
    ],
)
def test_static_checks_reject(source: str, code: str):
    assert code in {issue.code for issue in check_module_source(source, ALLOWED)}


def test_static_checks_accept_helpers_and_private_classes():
    source = "import re\nLIMIT = 3\nclass _Box:\n    def __init__(self):\n        self.n = 0\ndef _h(x):\n    return x\ndef pre_turn(state):\n    return None\n"
    assert check_module_source(source, ALLOWED) == []


def test_validate_messages_rules():
    ok = [
        USER,
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": "t", "args": {}}]},
        {"role": "tool", "content": "r", "tool_call_id": "1"},
    ]
    assert len(contract.validate_messages(ok)) == 3
    bad_cases = [
        [],
        [{"role": "assistant", "content": "x"}],
        [USER, {"role": "assistant", "content": "final"}],
        [USER, {"role": "tool", "content": "r", "tool_call_id": "zz"}],
        [USER, ok[1]],
        [USER, ok[1], USER],
        [USER, {"role": "system", "content": "x"}],
        [USER, {"role": "assistant", "content": "", "tool_calls": [{"id": 1}]}],
    ]
    for bad in bad_cases:
        with pytest.raises(contract.ContractViolation):
            contract.validate_messages(bad)


def test_hook_result_parsers():
    assert contract.parse_pre_turn({"note": "n", "stop": "s"})[1:] == ("n", "s")
    assert contract.parse_pre_tool({"args": {"a": 1}}) == ({"a": 1}, None)
    assert contract.parse_post_tool({"content": ""}) == ""
    assert contract.parse_pre_stop({"continue": "go"}) == "go"
    for parser, bad in [
        (contract.parse_pre_turn, {"bogus": 1}),
        (contract.parse_pre_turn, "x"),
        (contract.parse_pre_turn, {"note": ""}),
        (contract.parse_pre_tool, {"args": []}),
        (contract.parse_post_tool, {"content": 5}),
        (contract.parse_pre_stop, {"continue": None}),
    ]:
        with pytest.raises(contract.ContractViolation):
            parser(bad)


def test_store_is_content_addressed_and_tamper_evident(tmp_path: Path):
    spec, sources = load_directory(SEED_DIR)
    store = HarnessStore(tmp_path)
    first = store.put(spec, sources)
    assert store.put(spec, sources).version_id == first.version_id == content_hash(spec, sources)
    assert store.get(first.version_id).sources == sources
    changed = store.put(spec.child(first.version_id), {**sources, "control.py": sources["control.py"].replace("12", "20")})
    assert changed.version_id != first.version_id
    assert store.list_ids() == sorted([first.version_id, changed.version_id])
    target = first.path / "control.py"
    target.chmod(0o644)
    target.write_text(sources["control.py"].replace("12", "999"))
    with pytest.raises(HarnessIntegrityError):
        store.get(first.version_id)
    with pytest.raises(KeyError):
        store.get("hdeadbeef")
    with pytest.raises(KeyError):
        store.get("../etc")


def test_store_rejects_unsafe_modules(tmp_path: Path):
    spec, sources = load_directory(SEED_DIR)
    with pytest.raises(HarnessRejected):
        HarnessStore(tmp_path).put(spec, {**sources, "verify.py": "import socket\n"})


def test_spec_validation_and_no_privilege_growth():
    spec, _ = load_directory(SEED_DIR)
    data = spec.model_dump(mode="json")
    with pytest.raises(ValueError, match="exactly"):
        HarnessSpec.model_validate({**data, "modules": {"context": "context.py"}})
    with pytest.raises(ValueError, match="plain"):
        HarnessSpec.model_validate({**data, "modules": {**data["modules"], "verify": "../verify.py"}})
    assert_no_privilege_growth(spec.child("hparent"), spec)
    grown = [
        {"budgets": {**data["budgets"], "max_turns": 31}},
        {"budgets": {**data["budgets"], "max_tokens_per_case": 10**9}},
        {"allowed_imports": [*data["allowed_imports"], "os"]},
    ]
    for change in grown:
        with pytest.raises(PrivilegeGrowthError):
            assert_no_privilege_growth(HarnessSpec.model_validate({**data, **change}), spec)


def _sandbox(tmp_path: Path, **files: str) -> SandboxProcess:
    spec, sources = load_directory(SEED_DIR)
    for name, text in {**sources, **files}.items():
        (tmp_path / name).write_text(text)
    process = SandboxProcess(tmp_path, dict(spec.modules), spec.allowed_imports, hook_timeout_s=1.0)
    process.start()
    return process


HOSTILE = {
    "socket": "def pre_turn(state):\n    import socket\n    return None\n",
    "open": "def pre_turn(state):\n    return {'note': open('/etc/hosts').read()}\n",
    "subprocess": "def pre_turn(state):\n    import subprocess\n    return None\n",
    "os_environ": "def pre_turn(state):\n    import os\n    return {'note': str(os.environ)}\n",
    "builtins_escape": "def pre_turn(state):\n    return {'note': __builtins__['__import__']('os').getcwd()}\n",
    "exit": "def pre_turn(state):\n    raise SystemExit(3)\n",
}


@pytest.mark.parametrize("attack", sorted(HOSTILE))
def test_sandbox_denies_hostile_module_code(tmp_path: Path, attack: str):
    """Even if static checks were bypassed, the sandbox itself refuses (NFR-3)."""
    process = _sandbox(tmp_path, **{"control.py": HOSTILE[attack]})
    try:
        reply = process.call("control", "pre_turn", [_state()])
        assert not reply.ok
        assert process.call("context", "pre_turn", [_state()]).ok, "worker must survive a failing hook"
    finally:
        process.close()


def test_sandbox_has_no_secrets_and_kills_runaway_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    leak = "import json\ndef pre_turn(state):\n    return {'note': json.dumps(sorted(k for k in state)) }\n"
    process = _sandbox(tmp_path, **{"context.py": leak, "verify.py": "def pre_stop(state, s):\n    while True:\n        pass\n"})
    try:
        assert "sk-test" not in str(process.call("context", "pre_turn", [_state()]).result)
        with pytest.raises(SandboxError, match="timed out"):
            process.call("verify", "pre_stop", [_state(), None])
        assert process.dead_reason
        with pytest.raises(SandboxError):
            process.call("context", "pre_turn", [_state()])
    finally:
        process.close()


def test_sandbox_memory_persists_per_module_and_is_capped(tmp_path: Path):
    counter = "def pre_turn(state):\n    m = state['memory']\n    m['n'] = m.get('n', 0) + 1\n    return {'note': str(m['n'])}\n"
    hog = "def pre_stop(state, s):\n    state['memory']['x'] = 'y' * 100000\n    return None\n"
    process = _sandbox(tmp_path, **{"context.py": counter, "verify.py": hog})
    try:
        assert [process.call("context", "pre_turn", [_state()]).result["note"] for _ in range(3)] == ["1", "2", "3"]
        assert "size cap" in process.call("verify", "pre_stop", [_state(), None]).error
        assert set(process.executed.by_file["context.py"]) >= {1, 2, 3, 4}
    finally:
        process.close()


def test_session_composes_modules_in_order_and_fails_open(tmp_path: Path):
    spec, sources = load_directory(SEED_DIR)
    files = {
        **sources,
        "context.py": "def pre_turn(state):\n    return {'messages': state['messages'][-1:], 'note': 'ctx'}\n",
        "control.py": "def pre_turn(state):\n    return {'note': 'seen %d' % len(state['messages'])}\n",
        "action.py": "def pre_tool(state, call):\n    return {'args': {'page': 2}}\ndef post_tool(state, call, result):\n    return {'content': result['content'][:3]}\n",
        "verify.py": "def pre_stop(state, submission):\n    return {'continue': 5}\n",
    }
    harness = HarnessStore(tmp_path).put(spec, files)
    history = [USER, {"role": "assistant", "content": "a", "tool_calls": []}, {"role": "user", "content": "last"}]
    with HarnessSession(harness) as session:
        turn = session.pre_turn(_state(messages=history))
        assert turn.messages == [{"role": "user", "content": "last"}]
        assert turn.notes == ("ctx", "seen 1")
        assert turn.touched == ("context", "control")
        assert session.pre_tool(_state(), {"id": "1", "name": "t", "args": {"page": 1}}).args == {"page": 2}
        assert (
            session.post_tool(_state(), {"id": "1", "name": "t", "args": {}}, {"content": "abcdef", "status": "success"}).content == "abc"
        )
        assert session.pre_stop(_state(), None).feedback is None
        assert [e.hook for e in session.errors] == ["pre_stop"]
        assert "contract violation" in session.errors[0].error
