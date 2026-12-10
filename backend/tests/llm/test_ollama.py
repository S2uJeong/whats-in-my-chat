import json

import httpx
import pytest

from app.llm.embedder import OllamaEmbedder
from app.llm.ollama import OllamaLLM
from app.llm.provider import LLMOutputError, Usage


def transport(reply, seen):
    def handler(req: httpx.Request):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json=reply)
    return httpx.MockTransport(handler)


TOOLS = [{"name": "search", "description": "찾기", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}]
HISTORY = [
    {"role": "user", "content": "언제 만나?"},
    {"role": "assistant", "content": [{"type": "text", "text": "찾아볼게"},
                                      {"type": "tool_use", "id": "t1", "name": "search", "input": {"query": "토욜"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "[#14] 이번주 토욜"},
                                 {"type": "text", "text": "계속"}]},
]


async def test_request_conversion():
    seen = []
    llm = OllamaLLM({"verify": "qwen3:4b"}, num_ctx=8192,
                    transport=transport({"message": {"role": "assistant", "content": "ok"}}, seen))
    await llm.complete("verify", [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}], HISTORY, TOOLS)
    body = seen[0]
    assert body["model"] == "qwen3:4b" and body["stream"] is False and body["options"]["num_ctx"] == 8192
    assert body["think"] is False
    assert body["messages"][0] == {"role": "system", "content": "A\n\nB"}
    assert body["messages"][2] == {"role": "assistant", "content": "찾아볼게",
                                   "tool_calls": [{"function": {"name": "search", "arguments": {"query": "토욜"}}}]}
    assert body["messages"][3] == {"role": "tool", "content": "[#14] 이번주 토욜", "tool_name": "search"}
    assert body["messages"][4] == {"role": "user", "content": "계속"}
    assert body["tools"][0] == {"type": "function", "function": {"name": "search", "description": "찾기",
                                                                 "parameters": TOOLS[0]["input_schema"]}}


async def test_tool_choice_none_drops_tools():
    seen = []
    llm = OllamaLLM({"verify": "m"}, transport=transport({"message": {"content": "{}"}}, seen))
    await llm.complete("verify", [], HISTORY, TOOLS, tool_choice={"type": "none"})
    assert "tools" not in seen[0]


async def test_response_with_tool_calls_and_usage():
    reply = {"message": {"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": "search", "arguments": {"query": "책"}}}]},
             "prompt_eval_count": 120, "eval_count": 30, "done_reason": "stop"}
    llm = OllamaLLM({"input": "m"}, transport=transport(reply, []))
    r = await llm.complete("input", [], [{"role": "user", "content": "q"}], TOOLS)
    assert r.tool_calls[0].name == "search" and r.tool_calls[0].args == {"query": "책"}
    assert r.content == [{"type": "tool_use", "id": r.tool_calls[0].id, "name": "search", "input": {"query": "책"}}]
    assert r.usage == Usage(120, 30, 0, 0) and r.stop_reason == "tool_use"


async def test_string_arguments_are_parsed():
    reply = {"message": {"content": "", "tool_calls": [{"function": {"name": "search", "arguments": '{"query": "x"}'}}]}}
    r = await OllamaLLM({"input": "m"}, transport=transport(reply, [])).complete("input", [], [], TOOLS)
    assert r.tool_calls[0].args == {"query": "x"}


async def test_thinking_tags_stripped_from_text():
    reply = {"message": {"content": "<think>음...</think>\n{\"a\": 1}"}}
    r = await OllamaLLM({"input": "m"}, transport=transport(reply, [])).complete("input", [], [])
    assert r.text == '{"a": 1}'


async def test_http_error_raises_clear_message():
    def handler(req):
        return httpx.Response(404, json={"error": "model 'qwen3:4b' not found"})
    llm = OllamaLLM({"input": "qwen3:4b"}, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMOutputError, match="ollama pull qwen3:4b"):
        await llm.complete("input", [], [])


async def test_ollama_embedder():
    seen = []
    e = OllamaEmbedder("bge-m3", transport=transport({"embeddings": [[0.1] * 1024, [0.2] * 1024]}, seen))
    vecs = e.embed(["a", "b"])
    assert seen[0] == {"model": "bge-m3", "input": ["a", "b"]} and len(vecs) == 2 and len(vecs[0]) == 1024
