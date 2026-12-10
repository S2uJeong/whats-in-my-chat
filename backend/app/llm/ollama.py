"""Local models through an Ollama server (https://ollama.com), speaking Anthropic-shaped messages."""
from __future__ import annotations

import json
import re
import uuid

import httpx

from app.llm.provider import LLMOutputError, LLMResult, ToolCall, Usage

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _system_text(system: list[dict]) -> str:
    return "\n\n".join(b["text"] for b in system if b.get("type") == "text")


def _to_ollama_messages(system: list[dict], messages: list[dict]) -> list[dict]:
    out = []
    if system:
        out.append({"role": "system", "content": _system_text(system)})
    names: dict[str, str] = {}
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
            continue
        if m["role"] == "assistant":
            text = "".join(b["text"] for b in m["content"] if b["type"] == "text")
            calls = []
            for b in m["content"]:
                if b["type"] == "tool_use":
                    names[b["id"]] = b["name"]
                    calls.append({"function": {"name": b["name"], "arguments": b["input"]}})
            msg = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        texts = []
        for b in m["content"]:
            if b["type"] == "tool_result":
                out.append({"role": "tool", "content": str(b["content"]), "tool_name": names.get(b["tool_use_id"], "")})
            elif b["type"] == "text":
                texts.append(b["text"])
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


class OllamaLLM:
    def __init__(self, models: dict[str, str], base_url: str = "http://localhost:11434", num_ctx: int = 8192,
                 timeout: float = 600.0, transport: httpx.AsyncBaseTransport | None = None):
        self.models, self.num_ctx = models, num_ctx
        self.client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def complete(self, role, system, messages, tools=None, max_tokens=2048, tool_choice=None) -> LLMResult:
        model = self.models[role]
        body = {"model": model, "messages": _to_ollama_messages(system, messages), "stream": False,
                "think": False, "options": {"num_ctx": self.num_ctx, "num_predict": max_tokens}}
        if tools and not (tool_choice and tool_choice.get("type") == "none"):
            body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                               "parameters": t["input_schema"]}} for t in tools]
        try:
            resp = await self.client.post("/api/chat", json=body)
        except httpx.HTTPError as e:
            raise LLMOutputError(f"Ollama 서버에 연결하지 못했습니다 ({e}). `ollama serve`가 실행 중인지 확인하세요.") from e
        if resp.status_code >= 400:
            hint = f" 먼저 `ollama pull {model}`을 실행하세요." if resp.status_code == 404 else ""
            raise LLMOutputError(f"Ollama 오류 {resp.status_code}: {resp.text[:200]}.{hint}")
        data = resp.json()
        msg = data.get("message") or {}
        text = _THINK.sub("", msg.get("content") or "").strip()
        calls, content = [], []
        if text:
            content.append({"type": "text", "text": text})
        for c in msg.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            call = ToolCall(f"ol_{uuid.uuid4().hex[:12]}", fn.get("name", ""), args)
            calls.append(call)
            content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.args})
        usage = Usage(int(data.get("prompt_eval_count") or 0), int(data.get("eval_count") or 0), 0, 0)
        return LLMResult(text, calls, usage, "tool_use" if calls else (data.get("done_reason") or "stop"), content)
