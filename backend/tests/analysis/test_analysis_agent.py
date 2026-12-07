import json

import pytest

from app.agents.analysis.analysis_agent import analyze
from app.domain import QuestionType
from app.llm.embedder import FakeEmbedder
from app.llm.fake import FakeLLM
from app.llm.provider import LLMOutputError
from app.tools.conversation_tools import ConversationTools
from tests.helpers import seed
from tests.llm.helpers import res, tool_res

ANSWER = json.dumps({"answer": "토요일", "claims": [
    {"text": "토요일에 보기로 함", "citations": [{"seq": 1, "quote": "이번주 토욜"}]}], "not_found": False},
    ensure_ascii=False)


@pytest.fixture
def tools(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ"), ("다라", "좋아")])
    return ConversationTools(conn, cid, FakeEmbedder())


async def test_tool_loop_then_answer(tools):
    llm = FakeLLM({"analysis": [tool_res("search", {"query": "토욜"}), res(ANSWER)]})
    ans, usage = await analyze(llm, tools, "언제 만나?", QuestionType.SCHEDULE, [])
    assert ans.claims[0].citations[0].seq == 1 and not ans.not_found
    second = llm.calls[1][2]
    assert second[1]["role"] == "assistant" and second[1]["content"][0]["type"] == "tool_use"
    result = second[2]["content"][0]
    assert result["type"] == "tool_result" and "이번주 토욜 ㄱ" in result["content"]
    assert usage.input_tokens == 20


async def test_feedback_appended(tools):
    llm = FakeLLM({"analysis": [res(ANSWER)]})
    await analyze(llm, tools, "q", QuestionType.OTHER, [], feedback=["#999 없음"])
    assert "#999 없음" in str(llm.calls[0][2])


async def test_round_limit_forces_final(tools):
    llm = FakeLLM({"analysis": [tool_res("list_speakers", {}, f"t{i}") for i in range(6)] + [res(ANSWER)]})
    ans, _ = await analyze(llm, tools, "q", QuestionType.OTHER, [], max_tool_rounds=6)
    assert llm.calls[5][4] is None and llm.calls[6][4] == {"type": "none"}
    assert ans.answer == "토요일"


async def test_not_found(tools):
    llm = FakeLLM({"analysis": [res('{"answer":"대화에서 찾지 못했습니다.","claims":[],"not_found":true}')]})
    ans, _ = await analyze(llm, tools, "책?", QuestionType.OTHER, [])
    assert ans.not_found and ans.claims == []


async def test_bad_json_retried_then_error(tools):
    llm = FakeLLM({"analysis": [res("oops"), res("still")]})
    with pytest.raises(LLMOutputError):
        await analyze(llm, tools, "q", QuestionType.OTHER, [])


async def test_json_retry_after_tool_use_keeps_valid_structure(tools):
    llm = FakeLLM({"analysis": [tool_res("search", {"query": "토욜"}), res("음… 정리하면"), res(ANSWER)]})
    ans, _ = await analyze(llm, tools, "q", QuestionType.OTHER, [])
    assert ans.answer == "토요일"
    assert llm.calls[2][3] is not None and llm.calls[2][4] == {"type": "none"}
