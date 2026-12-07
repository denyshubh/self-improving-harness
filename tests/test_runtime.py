"""The LangChain adapter and runtime: budgets, hooks, stop handling and telemetry."""

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from harness_core.middleware import EpisodeLimits, from_neutral, to_neutral
from harness_core.runtime import run_episode
from harness_core.store import SEED_DIR, HarnessStore, load_directory
from harness_core.taskpack import Verdict
from tests.helpers import VALID_SUBMISSION, ScriptedModel, call

LIMITS = EpisodeLimits(max_turns=30, max_tokens=400_000)


@pytest.fixture(scope="module")
def spans() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):  # another test may already have configured telemetry
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


def _harness(tmp_path: Path, **files: str):
    spec, sources = load_directory(SEED_DIR)
    return HarnessStore(tmp_path / "h").put(spec, {**sources, **files})


def _run(pack, harness, model, limits=LIMITS, case_index=0):
    case = pack.cases("dev")[case_index]
    return case, run_episode(model=model, model_name="scripted", taskpack=pack, case=case, harness=harness, limits=limits)


def _profile(case):
    return call("get_merchant_profile", {"merchant_id": case.payload["merchant_id"]})


def test_submission_ends_episode_and_is_recorded(pack, seed_harness, spans):
    case = pack.cases("dev")[0]
    model = ScriptedModel(script=[_profile(case), call("submit_resolution", VALID_SUBMISSION, "t2")])
    _, result = _run(pack, seed_harness, model)
    assert result.stop_reason == "submitted"
    assert result.submission["categories"] == ["unexplained_variance"]
    assert result.turns == 2
    assert result.input_tokens == 200
    assert [e["type"] for e in result.events] == ["model", "tool", "model", "tool", "stop"]
    assert result.executed_lines["control.py"]
    finished = [s for s in spans.get_finished_spans() if s.attributes.get("harness.case.id") == case.case_id]
    by_name = {span.name: span for span in finished}
    # OpenTelemetry GenAI semantic conventions: span names, kinds and attributes.
    agent, chat = by_name["invoke_agent recon"], by_name["chat scripted"]
    tool = by_name["execute_tool get_merchant_profile"]
    assert agent.kind == SpanKind.INTERNAL
    assert chat.kind == SpanKind.CLIENT
    assert tool.kind == SpanKind.INTERNAL
    assert agent.attributes["gen_ai.operation.name"] == "invoke_agent"
    assert agent.attributes["gen_ai.agent.name"] == "recon"
    assert agent.attributes["gen_ai.agent.version"] == seed_harness.version_id
    assert agent.attributes["gen_ai.conversation.id"].startswith(case.case_id)
    assert agent.attributes["harness.stop_reason"] == "submitted"
    assert chat.attributes["gen_ai.operation.name"] == "chat"
    assert chat.attributes["gen_ai.provider.name"] == "anthropic"
    assert chat.attributes["gen_ai.request.model"] == "scripted"
    assert chat.attributes["gen_ai.usage.input_tokens"] == 100
    assert chat.attributes["gen_ai.usage.output_tokens"] > 0
    assert chat.parent is not None
    assert chat.parent.span_id == agent.context.span_id
    assert tool.attributes["gen_ai.operation.name"] == "execute_tool"
    assert tool.attributes["gen_ai.tool.name"] == "get_merchant_profile"
    assert tool.attributes["gen_ai.tool.call.id"] == "t1"
    assert tool.attributes["gen_ai.tool.type"] == "function"
    assert tool.attributes["harness.module"] == "none"
    assert tool.attributes["harness.tool.status"] == "success"
    assert all(s.attributes["harness.version"] == seed_harness.version_id for s in finished)
    assert all(s.status.status_code != StatusCode.ERROR for s in finished)
    assert not any(
        key.startswith(("gen_ai.input", "gen_ai.output", "gen_ai.tool.call.arguments")) for s in finished for key in s.attributes
    ), "message content is opt-in under the conventions and is never recorded"


def test_seed_turn_limit_stops_without_submission(pack, seed_harness):
    pack.cases("dev")[0]
    model = ScriptedModel(decide=lambda messages: call("calculate", {"expression": "1+1"}, f"c{len(messages)}"))
    _, result = _run(pack, seed_harness, model)
    assert result.stop_reason == "harness_stop:turn_limit"
    assert result.turns == 12
    assert result.submission is None


def test_runtime_budgets_bind_even_if_modules_never_stop(pack, tmp_path):
    """FR-8: the optimizer cannot raise budgets; the runtime enforces them, not the modules."""
    harness = _harness(tmp_path, **{"control.py": "def pre_turn(state):\n    return None\n"})
    loop = ScriptedModel(decide=lambda messages: call("calculate", {"expression": "2*3"}, f"c{len(messages)}"))
    _, by_turns = _run(pack, harness, loop, EpisodeLimits(max_turns=5, max_tokens=10**9))
    assert by_turns.stop_reason == "budget_exceeded:max_turns"
    assert by_turns.turns == 5
    _, by_tokens = _run(pack, harness, ScriptedModel(decide=loop.decide), EpisodeLimits(max_turns=30, max_tokens=250))
    assert by_tokens.stop_reason == "budget_exceeded:max_tokens"
    assert by_tokens.turns == 3
    _, by_spec = _run(pack, harness, ScriptedModel(decide=loop.decide), EpisodeLimits(max_turns=500, max_tokens=10**9))
    assert by_spec.turns == harness.spec.budgets.max_turns, "the spec ceiling still applies"


def test_prose_stop_is_no_submission_unless_verify_sends_agent_back(pack, seed_harness, tmp_path):
    _, plain = _run(pack, seed_harness, ScriptedModel(script=[AIMessage(content="I think it is fees.")]))
    assert plain.stop_reason == "model_stop"
    assert plain.submission is None

    nudge = (
        "def pre_stop(state, submission):\n"
        "    if submission is None and not state['memory'].get('done'):\n"
        "        state['memory']['done'] = True\n"
        "        return {'continue': 'Call submit_resolution now.'}\n"
        "    return None\n"
    )
    case = pack.cases("dev")[0]
    model = ScriptedModel(script=[_profile(case), AIMessage(content="It is fees."), call("submit_resolution", VALID_SUBMISSION, "t2")])
    _, nudged = _run(pack, _harness(tmp_path, **{"verify.py": nudge}), model)
    assert nudged.stop_reason == "submitted"
    assert any(e.get("hook") == "pre_stop" and e["modules"] == ["verify"] for e in nudged.events)
    assert any(isinstance(m, HumanMessage) and "submit_resolution now" in m.content for m in model.seen[-1])


def test_verify_can_hold_a_submission_and_action_can_block_and_rewrite(pack, tmp_path):
    files = {
        "verify.py": (
            "def pre_stop(state, submission):\n"
            "    if submission is not None and submission.get('confidence') == 'low':\n"
            "        return {'continue': 'Confidence is low; check again.'}\n"
            "    return None\n"
        ),
        "action.py": (
            "def pre_tool(state, call):\n"
            "    if call['name'] == 'calculate' and 'forbidden' in call['args'].get('expression', ''):\n"
            "        return {'block': 'expression not allowed'}\n"
            "    if call['name'] == 'calculate':\n"
            "        return {'args': {'expression': '40 + 2'}}\n"
            "    return None\n"
            "def post_tool(state, call, result):\n"
            "    return {'content': result['content'].replace('42', 'forty-two')}\n"
        ),
    }
    case = pack.cases("dev")[0]
    model = ScriptedModel(
        script=[
            _profile(case),
            call("calculate", {"expression": "forbidden"}, "t2"),
            call("calculate", {"expression": "1 + 1"}, "t3"),
            call("submit_resolution", VALID_SUBMISSION, "t4"),
            call("submit_resolution", {**VALID_SUBMISSION, "confidence": "high"}, "t5"),
        ]
    )
    _, result = _run(pack, _harness(tmp_path, **files), model)
    tools = [e for e in result.events if e["type"] == "tool"]
    assert [t["status"] for t in tools] == ["success", "blocked", "success", "held", "success"]
    assert "forty-two" in tools[2]["content"]
    assert tools[2]["rewritten_args"] == {"expression": "40 + 2"}
    assert result.submission["confidence"] == "high"


def test_context_rewrite_changes_what_the_model_sees_and_strips_thinking(pack, tmp_path):
    keep_recent = (
        "def pre_turn(state):\n"
        "    messages = state['messages']\n"
        "    if len(messages) <= 3:\n"
        "        return None\n"
        "    return {'messages': [messages[0]] + messages[-2:]}\n"
    )
    case = pack.cases("dev")[0]
    thinking = AIMessage(
        content=[{"type": "thinking", "thinking": "secret reasoning", "signature": "sig"}, {"type": "text", "text": "checking"}],
        tool_calls=[{"name": "calculate", "args": {"expression": "1+1"}, "id": "t2", "type": "tool_call"}],
    )
    model = ScriptedModel(
        script=[_profile(case), thinking, call("calculate", {"expression": "2+2"}, "t3"), call("submit_resolution", VALID_SUBMISSION, "t4")]
    )
    _, result = _run(pack, _harness(tmp_path, **{"context.py": keep_recent}), model)
    assert result.stop_reason == "submitted"
    assert [len(seen) for seen in model.seen] == [2, 4, 4, 4], "system + trimmed history"
    for seen in model.seen[2:]:
        assert all(isinstance(m.content, str) for m in seen if isinstance(m, AIMessage)), "thinking blocks must be gone"
    assert any(e.get("rewrote_history") for e in result.events if e["type"] == "hook")


def test_bad_context_rewrite_fails_open_and_is_recorded(pack, tmp_path):
    broken = "def pre_turn(state):\n    return {'messages': [{'role': 'assistant', 'content': 'prefill'}]}\n"
    case = pack.cases("dev")[0]
    model = ScriptedModel(script=[_profile(case), call("submit_resolution", VALID_SUBMISSION, "t2")])
    _, result = _run(pack, _harness(tmp_path, **{"context.py": broken}), model)
    assert result.stop_reason == "submitted"
    assert {e["module"] for e in result.hook_errors} == {"context"}
    assert "contract violation" in result.hook_errors[0]["error"]


def test_crashing_and_hanging_hooks_do_not_break_the_episode(pack, tmp_path):
    files = {
        "action.py": "def post_tool(state, call, result):\n    return {'content': result['missing']}\n",
        "verify.py": "def pre_stop(state, submission):\n    while True:\n        pass\n",
    }
    spec, sources = load_directory(SEED_DIR)
    fast = spec.model_copy(update={"budgets": spec.budgets.model_copy(update={"hook_timeout_s": 0.5})})
    harness = HarnessStore(tmp_path / "h").put(fast, {**sources, **files})
    case = pack.cases("dev")[0]
    model = ScriptedModel(script=[_profile(case), call("submit_resolution", VALID_SUBMISSION, "t2")])
    result = run_episode(model=model, model_name="scripted", taskpack=pack, case=case, harness=harness, limits=LIMITS)
    assert result.stop_reason == "submitted"
    errors = {(e["module"], e["hook"]) for e in result.hook_errors}
    assert ("action", "post_tool") in errors
    assert ("verify", "pre_stop") in errors


def test_invalid_submission_is_returned_to_the_agent_not_raised(pack, seed_harness):
    case = pack.cases("dev")[0]
    bad = {**VALID_SUBMISSION, "adjustment_minor": 5}
    model = ScriptedModel(script=[_profile(case), call("submit_resolution", bad, "t2"), call("submit_resolution", VALID_SUBMISSION, "t3")])
    _, result = _run(pack, seed_harness, model)
    assert result.stop_reason == "submitted"
    assert result.turns == 3
    tools = [e for e in result.events if e["type"] == "tool"]
    assert "escalation must not" in tools[1]["content"], "the agent is told exactly what to fix"


def test_refusal_is_a_distinct_stop_reason(pack, seed_harness):
    refusal = AIMessage(content="", response_metadata={"stop_reason": "refusal"})
    _, result = _run(pack, seed_harness, ScriptedModel(script=[refusal]))
    assert result.stop_reason == "refusal"
    assert result.submission is None


def test_message_conversion_round_trip():
    messages = [
        HumanMessage(content="task"),
        AIMessage(
            content=[{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "hi"}],
            tool_calls=[{"name": "t", "args": {"a": 1}, "id": "1", "type": "tool_call"}],
        ),
        ToolMessage(content="out", tool_call_id="1", name="t", status="error"),
    ]
    neutral = to_neutral(messages)
    assert neutral[1] == {"role": "assistant", "content": "hi", "tool_calls": [{"id": "1", "name": "t", "args": {"a": 1}}]}
    assert neutral[2]["status"] == "error"
    back = from_neutral(neutral)
    assert back[1].content == "hi"
    assert back[1].tool_calls[0]["name"] == "t"
    assert back[2].status == "error"
    assert Verdict(case_id="c", passed=True, reason="ok").invariants == ()
