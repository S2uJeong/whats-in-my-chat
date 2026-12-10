from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

ModelRole = Literal["input", "analysis", "verify"]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.input_tokens + o.input_tokens, self.output_tokens + o.output_tokens,
                     self.cache_read_tokens + o.cache_read_tokens, self.cache_write_tokens + o.cache_write_tokens)


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class LLMResult:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str
    content: list[dict] = field(default_factory=list)  # assistant blocks, for replay in tool loops


class LLMOutputError(Exception):
    pass


class LLM(Protocol):
    async def complete(self, role: ModelRole, system: list[dict], messages: list[dict],
                       tools: list[dict] | None = None, max_tokens: int = 2048,
                       tool_choice: dict | None = None) -> LLMResult: ...


class AnthropicLLM:
    def __init__(self, settings, client=None, models: dict | None = None):
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic()
        self.client = client
        self.models = models or {"input": settings.model_input, "analysis": settings.model_analysis,
                                 "verify": settings.model_verify}

    async def complete(self, role, system, messages, tools=None, max_tokens=2048, tool_choice=None) -> LLMResult:
        kw = dict(model=self.models[role], system=system, messages=messages, max_tokens=max_tokens)
        if tools:
            kw["tools"] = tools
            if tool_choice:
                kw["tool_choice"] = tool_choice
        r = await self.client.messages.create(**kw)
        text, calls, content = [], [], []
        for b in r.content:
            if b.type == "text":
                text.append(b.text)
                content.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
                content.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        u = r.usage
        usage = Usage(u.input_tokens or 0, u.output_tokens or 0,
                      getattr(u, "cache_read_input_tokens", 0) or 0,
                      getattr(u, "cache_creation_input_tokens", 0) or 0)
        return LLMResult("".join(text), calls, usage, r.stop_reason, content)


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str):
    """Parse model output that should be JSON, tolerating prose and code fences around it."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for m in _FENCE.finditer(text):
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return dec.raw_decode(text, i)[0]
            except json.JSONDecodeError:
                continue
    raise json.JSONDecodeError("no JSON found", text, 0)


async def complete_json(llm: LLM, role: ModelRole, system: list[dict], messages: list[dict],
                        max_tokens: int = 2048) -> tuple[dict | list, Usage]:
    r = await llm.complete(role, system, messages, None, max_tokens)
    usage = r.usage
    try:
        return parse_json(r.text), usage
    except (json.JSONDecodeError, ValueError):
        retry = messages + [{"role": "assistant", "content": r.text or "(empty)"},
                            {"role": "user", "content": "JSON만 다시 출력하세요. 다른 텍스트는 쓰지 마세요."}]
        r2 = await llm.complete(role, system, retry, None, max_tokens)
        usage = usage + r2.usage
        try:
            return parse_json(r2.text), usage
        except (json.JSONDecodeError, ValueError) as e:
            raise LLMOutputError(r2.text) from e
