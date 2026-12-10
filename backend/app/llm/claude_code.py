"""Claude through the Claude Code CLI (`claude -p`), signed in with a Claude plan (Pro/Max) instead of an API key.

For personal, local use only: Anthropic does not allow routing other people's requests through plan credentials,
so a public demo must use the Anthropic API provider. Run `claude login` once on the machine first.

The CLI has no way to receive our tool definitions, so tool use is emulated: the tools are described in the system
prompt, the model answers {"tool_calls": [...]} to call them, and earlier calls and results are replayed as text.
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid

from app.llm.provider import LLMOutputError, LLMResult, ToolCall, Usage, parse_json

TOOL_PROTOCOL = """

## 도구 사용 (이 환경의 규칙)
도구가 필요하면 다른 글 없이 아래 JSON 하나만 출력한다. 여러 개를 한 번에 불러도 된다.
{"tool_calls": [{"name": "<도구 이름>", "args": {<인자>}}]}
도구 결과는 다음 입력의 대화록에 [도구 결과]로 들어온다. 도구가 더 필요 없으면 원래 지시대로 최종 답을 출력한다.

사용할 수 있는 도구:
"""
FINAL_ONLY = "\n\n지금은 도구를 쓸 수 없다. 지금까지의 대화록만으로 최종 답을 출력한다."


async def _run(argv: list[str], stdin: str, env: dict) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(*argv, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE, env=env)
    out, err = await proc.communicate(stdin.encode())
    return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")


def _transcript(messages: list[dict]) -> str:
    names: dict[str, str] = {}
    parts = []
    for m in messages:
        who = "사용자" if m["role"] == "user" else "assistant"
        if isinstance(m["content"], str):
            parts.append(f"[{who}]\n{m['content']}")
            continue
        for b in m["content"]:
            if b["type"] == "text":
                parts.append(f"[{who}]\n{b['text']}")
            elif b["type"] == "tool_use":
                names[b["id"]] = b["name"]
                call = {"tool_calls": [{"name": b["name"], "args": b["input"]}]}
                parts.append(f"[assistant 도구 호출]\n{json.dumps(call, ensure_ascii=False)}")
            elif b["type"] == "tool_result":
                parts.append(f"[도구 결과: {names.get(b['tool_use_id'], '?')}]\n{b['content']}")
    parts.append("[assistant] 위 대화록에 이어 assistant의 다음 응답만 출력하라.")
    return "\n\n".join(parts)


class ClaudeCodeLLM:
    def __init__(self, models: dict[str, str], binary: str = "claude", runner=None, timeout: float = 600.0):
        self.models, self.binary, self.runner, self.timeout = models, binary, runner or _run, timeout

    async def complete(self, role, system, messages, tools=None, max_tokens=2048, tool_choice=None) -> LLMResult:
        sysprompt = "\n\n".join(b["text"] for b in system if b.get("type") == "text")
        use_tools = bool(tools) and not (tool_choice and tool_choice.get("type") == "none")
        if use_tools:
            sysprompt += TOOL_PROTOCOL + "\n".join(
                f"- {t['name']}: {t.get('description', '')} 인자 스키마: {json.dumps(t['input_schema'], ensure_ascii=False)}"
                for t in tools)
        elif tools:
            sysprompt += FINAL_ONLY
        argv = [self.binary, "-p", "--model", self.models[role], "--output-format", "json",
                "--system-prompt", sysprompt, "--tools", "", "--max-turns", "1",
                "--no-session-persistence", "--strict-mcp-config"]
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        try:
            code, out, err = await asyncio.wait_for(self.runner(argv, _transcript(messages), env), self.timeout)
        except FileNotFoundError as e:
            raise LLMOutputError(f"`{self.binary}` 명령을 찾지 못했습니다. Claude Code를 설치하고 `claude login`을 하세요.") from e
        try:
            data = json.loads(out)
        except json.JSONDecodeError as e:
            raise LLMOutputError(f"claude -p 출력이 JSON이 아닙니다 (exit {code}): {(err or out)[:300]}") from e
        if data.get("is_error") or code != 0:
            raise LLMOutputError(f"claude -p 실패: {str(data.get('result'))[:300]} — `claude login`으로 로그인했는지 확인하세요.")
        text = str(data.get("result") or "").strip()
        u = data.get("usage") or {}
        usage = Usage(int(u.get("input_tokens") or 0), int(u.get("output_tokens") or 0),
                      int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0))
        calls = []
        if use_tools:
            try:
                parsed = parse_json(text)
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list):
                for c in parsed["tool_calls"]:
                    if isinstance(c, dict) and c.get("name"):
                        calls.append(ToolCall(f"cc_{uuid.uuid4().hex[:12]}", str(c["name"]), dict(c.get("args") or {})))
        if calls:
            content = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in calls]
            return LLMResult("", calls, usage, "tool_use", content)
        return LLMResult(text, [], usage, "end_turn", [{"type": "text", "text": text}])
