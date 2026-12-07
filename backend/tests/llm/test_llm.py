from types import SimpleNamespace

import pytest

from app.config import Settings
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.llm.provider import AnthropicLLM, LLMOutputError, Usage, complete_json
from tests.llm.helpers import res


async def test_fake_llm_queues_per_role():
    llm = FakeLLM({"input": [res("a")], "analysis": [res("b")]})
    assert (await llm.complete("analysis", [], [])).text == "b"
    assert llm.calls[0][0] == "analysis" and llm.calls[0][3] is None


def test_usage_add():
    assert Usage(1, 2, 3, 4) + Usage(1, 1, 1, 1) == Usage(2, 3, 4, 5)


async def test_anthropic_picks_model_by_role_and_parses():
    seen = {}

    async def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="hi"),
                     SimpleNamespace(type="tool_use", id="x", name="search", input={"query": "q"})],
            usage=SimpleNamespace(input_tokens=3, output_tokens=4, cache_read_input_tokens=None,
                                  cache_creation_input_tokens=2),
            stop_reason="tool_use")

    llm = AnthropicLLM(Settings(), client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    r = await llm.complete("verify", [{"type": "text", "text": "s"}], [{"role": "user", "content": "q"}])
    assert seen["model"] == "claude-sonnet-5-5" and "tools" not in seen
    assert r.text == "hi" and r.tool_calls[0].name == "search"
    assert r.usage == Usage(3, 4, 0, 2)
    assert r.content[1] == {"type": "tool_use", "id": "x", "name": "search", "input": {"query": "q"}}


async def test_complete_json_retries_once():
    llm = FakeLLM({"input": [res("not json"), res('{"a": 1}')]})
    data, usage = await complete_json(llm, "input", [], [{"role": "user", "content": "q"}])
    assert data == {"a": 1} and usage == Usage(20, 10, 0, 0)


async def test_complete_json_fails_after_retry():
    llm = FakeLLM({"input": [res("x"), res("y")]})
    with pytest.raises(LLMOutputError):
        await complete_json(llm, "input", [], [{"role": "user", "content": "q"}])


async def test_complete_json_strips_code_fence():
    llm = FakeLLM({"input": [res('```json\n{"a": 2}\n```')]})
    assert (await complete_json(llm, "input", [], []))[0] == {"a": 2}


def test_fake_embedder_deterministic():
    e = FakeEmbedder()
    assert e.embed(["x"]) == e.embed(["x"]) and len(e.embed(["x"])[0]) == 1024
    assert e.embed(["x"]) != e.embed(["y"])


async def test_fake_llm_rejects_tool_blocks_without_tools():
    llm = FakeLLM({"analysis": [res("x")]})
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "s", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "r"}]}]
    with pytest.raises(AssertionError, match="tools"):
        await llm.complete("analysis", [], msgs, None)


async def test_fake_llm_rejects_consecutive_same_role():
    llm = FakeLLM({"analysis": [res("x")]})
    with pytest.raises(AssertionError, match="alternate"):
        await llm.complete("analysis", [], [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])


def test_parse_json_with_prose_and_fence():
    from app.llm.provider import parse_json
    assert parse_json('검색 결과를 보면...\n```json\n{"a": 1}\n```\n끝') == {"a": 1}
    assert parse_json('답은 다음과 같다 {"a": [1, 2]} 이상') == {"a": [1, 2]}
    assert parse_json('결과: [{"index": 0}]') == [{"index": 0}]


async def test_anthropic_passes_tool_choice():
    seen = {}

    async def create(**kw):
        seen.update(kw)
        return SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=1, output_tokens=1),
                               stop_reason="end_turn")

    llm = AnthropicLLM(Settings(), client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    await llm.complete("analysis", [], [], tools=[{"name": "t"}], tool_choice={"type": "none"})
    assert seen["tool_choice"] == {"type": "none"}
