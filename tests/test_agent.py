import json
from pathlib import Path

import pytest

from grid_agent.agent import run_agent
from grid_agent.model import ModelTurn, OpenAICompatModel, ScriptedModel, ToolCall, Usage, call, say
from grid_agent.runlog import RunLog
from grid_agent.tools import ToolBox


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body


def chat_body(message, usage=None):
    return {"choices": [{"message": message}],
            "usage": usage or {"prompt_tokens": 120, "completion_tokens": 30, "cost": 0.0012}}


async def test_the_model_cannot_see_an_approval_parameter(datasets, tmp_path):
    async with ToolBox.open(datasets['jan'], tmp_path) as tb:
        specs = {s["function"]["name"]: s["function"] for s in tb.specs()}
    assert set(specs) == {"list_zones", "day_ahead_prices", "price_summary", "daily_spread",
                          "plan_schedule", "submit_schedule"}
    assert list(specs["submit_schedule"]["parameters"]["properties"]) == ["schedule_id"]


async def test_run_log_records_events_without_price_data(datasets, tmp_path):
    log = RunLog(tmp_path / "runs")
    async with ToolBox.open(datasets['jan'], tmp_path) as tb:
        model = ScriptedModel([call("day_ahead_prices", {"zone": "GR", "date": "2026-01-12"}),
                               say("Got the prices.")])
        result = await run_agent("Read the prices.", model, tb, log)
    events = log.read(result.run_id)
    assert [e["event"] for e in events] == ["start", "model", "tool", "model", "end"]
    assert events[2]["tool"] == "day_ahead_prices" and events[2]["outcome"] == "ok"
    assert events[2]["result"]["chars"] > 1000          # a size and a fingerprint, no content
    assert "eur_per_mwh" not in (tmp_path / "runs" / f"{result.run_id}.jsonl").read_text()
    assert events[-1]["status"] == "completed"


async def test_a_crashing_tool_does_not_take_the_loop_down(datasets, tmp_path, monkeypatch):
    async with ToolBox.open(datasets['jan'], tmp_path) as tb:
        async def boom(*a, **k):
            raise RuntimeError("secret internal detail")
        monkeypatch.setattr(tb, "_plan", boom)
        model = ScriptedModel([call("plan_schedule", {"zone": "GR", "date": "2026-01-12"}),
                               say("The tool failed.")])
        result = await run_agent("Plan.", model, tb, RunLog(None))
    assert result.status == "completed"
    reply = next(m["content"] for m in result.messages if m["role"] == "tool")
    assert "secret internal detail" not in reply


async def test_openai_compatible_model_parses_tool_calls_and_cost():
    seen = {}

    def post(url, json, timeout, headers):
        seen["url"], seen["auth"], seen["tools"] = url, headers["Authorization"], json["tools"]
        return FakeResponse(200, chat_body({"content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "list_zones", "arguments": "{}"}}]}))

    m = OpenAICompatModel("https://api.example.com/v1/", "KEY", "some/model", post=post)
    turn = await m.next([{"role": "user", "content": "hi"}], [{"type": "function"}])
    assert turn.tool_calls == [ToolCall("c1", "list_zones", {})]
    assert (turn.usage.input_tokens, turn.usage.output_tokens, turn.usage.cost_usd) == (120, 30, 0.0012)
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["auth"] == "Bearer KEY"


async def test_invalid_tool_arguments_are_flagged_not_executed(datasets, tmp_path):
    def post(url, json, timeout, headers):
        return FakeResponse(200, chat_body({"content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "submit_schedule", "arguments": "{not json"}}]}))

    m = OpenAICompatModel("https://x/v1", "KEY", "m", post=post)
    turn = await m.next([], [])
    assert "__invalid_arguments__" in turn.tool_calls[0].args
    async with ToolBox.open(datasets['jan'], tmp_path) as tb:
        res = await tb.call(turn.tool_calls[0].name, turn.tool_calls[0].args)
    assert res.is_error and "Invalid tool arguments" in res.content


async def test_api_errors_do_not_leak_the_response_body():
    def post(url, json, timeout, headers):
        return FakeResponse(401, {"error": "bad key sk-secret-value"})

    m = OpenAICompatModel("https://x/v1", "KEY", "m", post=post)
    with pytest.raises(RuntimeError) as e:
        await m.next([], [])
    assert "sk-secret-value" not in str(e.value) and "401" in str(e.value)


async def test_resuming_keeps_counting_steps_and_cost(datasets, tmp_path):
    async with ToolBox.open(datasets["jan"], tmp_path) as box:
        first = await run_agent("go", ScriptedModel([say("one", cost_usd=0.2)]), box, RunLog(None),
                                max_steps=3, max_cost_usd=0.3)
        second = await run_agent("again", ScriptedModel([say("two", cost_usd=0.2)]), box,
                                 RunLog(None), max_steps=3, max_cost_usd=0.3, prior=first)
        assert second.steps == 2 and second.usage.cost_usd >= 0.4
        third = await run_agent("more", ScriptedModel([say("three")]), box, RunLog(None),
                                max_steps=3, max_cost_usd=0.3, prior=second)
    assert third.status == "budget_exceeded"


async def test_token_limit_and_per_turn_call_cap(datasets, tmp_path):
    async with ToolBox.open(datasets["jan"], tmp_path) as box:
        r = await run_agent("go", ScriptedModel([say("x")]), box, RunLog(None), max_total_tokens=50)
        assert r.status == "budget_exceeded"

        many = ModelTurn(tool_calls=[ToolCall(f"c{i}", "list_zones", {}) for i in range(5)],
                         usage=Usage(10, 5, 0.0))
        r2 = await run_agent("go", ScriptedModel([lambda m: many, say("done")]), box, RunLog(None),
                             max_tool_calls_per_turn=2)
    tool_msgs = [m for m in r2.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 5 and sum("Not run" in m["content"] for m in tool_msgs) == 3


def test_a_run_log_that_cannot_be_written_does_not_stop_the_run(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("x")
    log = RunLog(blocked / "sub")
    log.event("r", "start")
    assert log.errors == 1
