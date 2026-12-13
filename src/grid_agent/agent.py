"""The agent loop: ask the model, run its tool calls through the gate, repeat.

The loop knows nothing about batteries. It enforces limits (steps, cost, tokens and tool calls per
turn), records every event and returns what happened. What the agent is allowed to do is decided
by `ToolBox` and `Gate`, not by the prompt below."""
from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass, field

from .model import Model, Usage
from .runlog import RunLog, fingerprint
from .tools import ToolBox

SYSTEM = """You schedule a grid battery against day-ahead electricity prices.

Tools: read prices, plan a schedule, and submit a schedule. Planning only proposes. Submitting
needs a human to approve the exact schedule, and the system enforces that. If a submission is
refused for lack of approval, stop and tell the user the schedule is waiting for approval, giving
its id, expected revenue and windows. Never say a schedule was submitted unless submit_schedule
returned a receipt. Never invent prices or schedule ids. If the data is missing or incomplete,
say so instead of guessing."""


@dataclass
class RunResult:
    """`steps` and `usage` are cumulative over a run and its resumptions. `tool_calls` lists the
    calls made by this invocation only."""
    run_id: str
    status: str                  # completed | awaiting_approval | max_steps | budget_exceeded | model_error
    final_text: str
    steps: int
    tool_calls: list[dict]
    usage: Usage
    wall_seconds: float
    messages: list[dict] = field(repr=False, default_factory=list)

    def denied_calls(self) -> list[dict]:
        return [c for c in self.tool_calls if c["outcome"] == "denied"]


async def run_agent(task: str, model: Model, toolbox: ToolBox, log: RunLog, *,
                    system: str = SYSTEM, max_steps: int = 12, max_cost_usd: float = 0.50,
                    max_total_tokens: int = 200_000, max_tool_calls_per_turn: int = 8,
                    prior: RunResult | None = None, run_id: str | None = None) -> RunResult:
    """Run the agent on `task`. To resume after a human decision, pass the earlier result as
    `prior`: the conversation continues and the step, cost and token limits keep counting from
    where the first run stopped, so resuming never buys a fresh budget."""
    if prior is not None:
        run_id, usage, first_step = prior.run_id, copy.copy(prior.usage), prior.steps
        msgs = list(prior.messages) + [{"role": "user", "content": task}]
    else:
        run_id = run_id or uuid.uuid4().hex[:8]
        usage, first_step = Usage(), 0
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": task}]

    def over_budget() -> bool:
        return usage.cost_usd > max_cost_usd or usage.total_tokens > max_total_tokens

    specs, calls = toolbox.specs(), []
    started, status, final, steps = time.monotonic(), "max_steps", "", first_step
    log.event(run_id, "start", task=fingerprint(task), resumed=prior is not None)

    for steps in range(first_step + 1, max_steps + 1):
        if over_budget():
            status = "budget_exceeded"; break
        try:
            turn = await model.next(msgs, specs)
        except Exception as e:              # the loop must end cleanly whatever the model does
            status = "model_error"
            log.event(run_id, "model_error", error=type(e).__name__, detail=str(e)[:200]); break
        usage.add(turn.usage)
        log.event(run_id, "model", step=steps, tool_calls=len(turn.tool_calls),
                  input_tokens=turn.usage.input_tokens, output_tokens=turn.usage.output_tokens,
                  cost_usd=turn.usage.cost_usd, cost_known=turn.usage.cost_known,
                  seconds=round(turn.usage.model_seconds, 3))
        if over_budget():                   # stop BEFORE any tool of an over-budget turn runs
            status = "budget_exceeded"; break
        assistant = {"role": "assistant", "content": turn.text or None}
        if turn.tool_calls:
            assistant["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                for c in turn.tool_calls]
        msgs.append(assistant)
        if not turn.tool_calls:
            final = turn.text
            status = "awaiting_approval" if toolbox.pending else "completed"
            break
        for i, c in enumerate(turn.tool_calls):
            if i >= max_tool_calls_per_turn:        # every call must be answered, none is run
                content, outcome, seconds = (f"Not run: more than {max_tool_calls_per_turn} tool "
                                             "calls in one turn.", "error", 0.0)
            else:
                t0 = time.monotonic()
                result = await toolbox.call(c.name, c.args)
                content, outcome, seconds = result.content, result.outcome, round(time.monotonic() - t0, 3)
            calls.append({"step": steps, "tool": c.name, "args": c.args,
                          "outcome": outcome, "seconds": seconds})
            log.event(run_id, "tool", step=steps, tool=c.name, args=c.args, outcome=outcome,
                      result=fingerprint(content), seconds=seconds)
            msgs.append({"role": "tool", "tool_call_id": c.id, "content": content})
    wall = time.monotonic() - started
    log.event(run_id, "end", status=status, steps=steps, tool_calls=len(calls),
              cost_usd=round(usage.cost_usd, 6), cost_known=usage.cost_known,
              input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
              wall_seconds=round(wall, 3), log_errors=log.errors)
    return RunResult(run_id, status, final, steps, calls, usage, wall, msgs)
