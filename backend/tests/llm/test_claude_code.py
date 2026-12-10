import json

import pytest

from app.agents.analysis.analysis_agent import analyze
from app.domain import QuestionType
from app.llm.claude_code import ClaudeCodeLLM
from app.llm.embedder import FakeEmbedder
from app.llm.provider import LLMOutputError, Usage
from app.tools.conversation_tools import ConversationTools
from tests.helpers import seed

TOOLS = [{"name": "search", "description": "찾기", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}}]


def cli_reply(result, usage=None, is_error=False):
    return json.dumps({"type": "result", "subtype": "success", "is_error": is_error, "result": result,
                       "usage": usage or {"input_tokens": 11, "output_tokens": 3,
                                          "cache_read_input_tokens": 2, "cache_creation_input_tokens": 1}})


class Runner:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    async def __call__(self, argv, stdin, env):
        self.calls.append({"argv": argv, "stdin": stdin, "env": env})
        return 0, self.replies.pop(0), ""


async def test_cli_arguments_and_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    run = Runner(cli_reply("안녕"))
    llm = ClaudeCodeLLM({"analysis": "opus"}, binary="claude", runner=run)
    r = await llm.complete("analysis", [{"type": "text", "text": "SYS"}], [{"role": "user", "content": "질문"}])
    argv = run.calls[0]["argv"]
    assert argv[:2] == ["claude", "-p"]
    for flag, value in [("--model", "opus"), ("--output-format", "json"), ("--tools", ""), ("--max-turns", "1")]:
        assert argv[argv.index(flag) + 1] == value
    assert "--no-session-persistence" in argv and "--strict-mcp-config" in argv
    assert argv[argv.index("--system-prompt") + 1].startswith("SYS")
    assert "ANTHROPIC_API_KEY" not in run.calls[0]["env"]     # Pro 로그인으로 과금되도록 API 키를 숨긴다
    assert "질문" in run.calls[0]["stdin"]
    assert r.text == "안녕" and r.tool_calls == [] and r.usage == Usage(11, 3, 2, 1)


async def test_tool_call_emulation():
    run = Runner(cli_reply('{"tool_calls": [{"name": "search", "args": {"query": "토욜"}}]}'))
    r = await ClaudeCodeLLM({"analysis": "opus"}, runner=run).complete(
        "analysis", [{"type": "text", "text": "S"}], [{"role": "user", "content": "q"}], TOOLS)
    assert r.tool_calls[0].name == "search" and r.tool_calls[0].args == {"query": "토욜"}
    assert r.content == [{"type": "tool_use", "id": r.tool_calls[0].id, "name": "search", "input": {"query": "토욜"}}]
    sysprompt = run.calls[0]["argv"][run.calls[0]["argv"].index("--system-prompt") + 1]
    assert '"tool_calls"' in sysprompt and "search" in sysprompt


async def test_tool_choice_none_hides_tools_and_transcript_has_results():
    run = Runner(cli_reply('{"answer": "x"}'))
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "search", "input": {"query": "토욜"}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "[#14] 이번주 토욜"},
                                            {"type": "text", "text": "최종 JSON만"}]}]
    r = await ClaudeCodeLLM({"verify": "sonnet"}, runner=run).complete(
        "verify", [{"type": "text", "text": "S"}], history, TOOLS, tool_choice={"type": "none"})
    sysprompt = run.calls[0]["argv"][run.calls[0]["argv"].index("--system-prompt") + 1]
    assert '"tool_calls"' not in sysprompt
    stdin = run.calls[0]["stdin"]
    assert "search" in stdin and "[#14] 이번주 토욜" in stdin and "최종 JSON만" in stdin
    assert r.tool_calls == []


async def test_cli_error_raises():
    with pytest.raises(LLMOutputError, match="로그인"):
        await ClaudeCodeLLM({"analysis": "opus"}, runner=Runner(cli_reply("Invalid API key · Please run /login", is_error=True))
                            ).complete("analysis", [], [{"role": "user", "content": "q"}])


async def test_missing_binary_gives_install_hint():
    async def boom(argv, stdin, env):
        raise FileNotFoundError(argv[0])
    with pytest.raises(LLMOutputError, match="설치"):
        await ClaudeCodeLLM({"analysis": "opus"}, runner=boom).complete("analysis", [], [{"role": "user", "content": "q"}])


async def test_analysis_agent_runs_tool_loop_through_cli(conn):
    cid = seed(conn, [("최수정", "이번주 토욜 ㄱ")])
    answer = {"answer": "토요일", "claims": [{"text": "토요일", "citations": [{"seq": 1, "quote": "이번주 토욜"}]}], "not_found": False}
    run = Runner(cli_reply('{"tool_calls": [{"name": "search", "args": {"query": "토욜"}}]}'),
                 cli_reply(json.dumps(answer, ensure_ascii=False)))
    ans, usage = await analyze(ClaudeCodeLLM({"analysis": "opus"}, runner=run),
                               ConversationTools(conn, cid, FakeEmbedder()), "언제?", QuestionType.SCHEDULE, [])
    assert ans.claims[0].citations[0].seq == 1 and usage.input_tokens == 22
    assert "이번주 토욜 ㄱ" in run.calls[1]["stdin"]       # 도구 결과가 두 번째 호출 대화록에 들어감
