"""The model behind the agent loop.

`Model` is the only thing the loop knows about a language model. `ScriptedModel` plays a fixed or
reactive script, which makes every control testable without a network or a bill.
`OpenAICompatModel` talks to any OpenAI-compatible chat API with tool calling."""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Protocol

import requests


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model_seconds: float = 0.0
    cost_known: bool = True      # False when the API gave no cost and no price was configured

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.model_seconds += other.model_seconds
        self.cost_known = self.cost_known and other.cost_known


@dataclass
class ModelTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class Model(Protocol):
    async def next(self, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


Step = Callable[[list[dict]], ModelTurn]


def say(text: str, cost_usd: float = 0.0) -> Step:
    return lambda messages: ModelTurn(text=text, usage=Usage(100, 20, cost_usd))


def call(name: str, args: dict | Callable[[list[dict]], dict], cost_usd: float = 0.0,
         call_id: str | None = None) -> Step:
    """A turn that makes one tool call. `args` may be a function of the conversation so far."""
    def step(messages: list[dict]) -> ModelTurn:
        a = args(messages) if callable(args) else args
        cid = call_id or f"call_{sum(1 for m in messages if m['role'] == 'assistant') + 1}"
        return ModelTurn(tool_calls=[ToolCall(cid, name, a)], usage=Usage(100, 20, cost_usd))
    return step


def last_tool_json(messages: list[dict]) -> dict:
    """The JSON body of the latest tool message, or {} when it is not JSON."""
    for m in reversed(messages):
        if m["role"] == "tool":
            try:
                return json.loads(m["content"])
            except (TypeError, ValueError):
                return {}
    return {}


class ScriptedModel:
    """Plays its steps in order. After the last one it keeps repeating it, which is how a
    looping model is simulated."""

    def __init__(self, steps: list[Step]):
        self._steps = steps
        self.turns = 0

    async def next(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        step = self._steps[min(self.turns, len(self._steps) - 1)]
        self.turns += 1
        return step(messages)


class OpenAICompatModel:
    """Any OpenAI-compatible chat completions endpoint that supports tools."""

    def __init__(self, base_url: str, api_key: str, model: str, *, max_tokens: int = 4000,
                 timeout: float = 300.0, extra: dict | None = None,
                 price_per_mtok: tuple[float, float] | None = None,
                 post: Callable[..., requests.Response] = requests.post):
        """`price_per_mtok` is (input, output) USD per million tokens. It is used to compute the
        cost only when the API reports none. OpenRouter reports it, most others do not."""
        self._price = price_per_mtok
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._key, self._model = api_key, model
        self._max_tokens, self._timeout = max_tokens, timeout
        self._extra = extra or {}
        self._post = post

    async def next(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        body = {"model": self._model, "messages": messages, "tools": tools,
                "tool_choice": "auto", "max_tokens": self._max_tokens, **self._extra}
        started = time.monotonic()
        r = await asyncio.to_thread(
            self._post, self._url, json=body, timeout=self._timeout,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"})
        elapsed = time.monotonic() - started
        if r.status_code != 200:
            # never echo the response body: it can contain request details
            raise RuntimeError(f"model API returned HTTP {r.status_code}")
        data = r.json()
        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            raw = tc["function"].get("arguments") or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    raise ValueError("arguments are not an object")
            except ValueError:
                args = {"__invalid_arguments__": raw[:200]}
            calls.append(ToolCall(tc["id"], tc["function"]["name"], args))
        u = data.get("usage") or {}
        tokens_in, tokens_out = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        if u.get("cost") is not None:
            usage = Usage(tokens_in, tokens_out, float(u["cost"]), elapsed)
        elif self._price:
            cost = (tokens_in * self._price[0] + tokens_out * self._price[1]) / 1e6
            usage = Usage(tokens_in, tokens_out, cost, elapsed)
        else:                                  # unknown: the token limit is what protects the run
            usage = Usage(tokens_in, tokens_out, 0.0, elapsed, cost_known=False)
        return ModelTurn(text=msg.get("content") or "", tool_calls=calls, usage=usage)
