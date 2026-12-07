from __future__ import annotations

import json

from app.domain import Answer, QuestionType
from app.llm.provider import LLM, LLMOutputError, Usage, parse_json
from app.prompting.assemble import build_system
from app.prompting.rules import Rule

FINAL_NUDGE = "도구 없이 지금까지 찾은 내용으로 최종 JSON만 출력하세요."
JSON_NUDGE = "출력 형식에 맞는 JSON만 다시 출력하세요. 다른 텍스트는 쓰지 마세요."


def _add_user_text(messages: list[dict], text: str) -> None:
    last = messages[-1]
    if last["role"] == "user" and isinstance(last["content"], list):
        last["content"].append({"type": "text", "text": text})
    else:
        messages.append({"role": "user", "content": text})


async def analyze(llm: LLM, tools, question: str, qtype: QuestionType, rules: list[Rule],
                  feedback: list[str] | None = None, max_tool_rounds: int = 6) -> tuple[Answer, Usage]:
    system = build_system("analysis", qtype, rules)
    user = question
    if feedback:
        user += "\n\n이전 답의 검증 실패 사유:\n" + "\n".join(f"- {f}" for f in feedback)
    messages: list[dict] = [{"role": "user", "content": user}]
    usage = Usage()
    rounds = 0
    json_retry = False
    while True:
        use_tools = rounds < max_tool_rounds
        if not use_tools and rounds == max_tool_rounds:
            _add_user_text(messages, FINAL_NUDGE)
        # Always send the tool definitions: the API rejects tool blocks in history without them.
        r = await llm.complete("analysis", system, messages, tools.TOOL_SPECS, 4096,
                               None if use_tools else {"type": "none"})
        usage = usage + r.usage
        if r.tool_calls and use_tools:
            messages.append({"role": "assistant", "content": r.content})
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": c.id, "content": tools.call(c.name, c.args)}
                for c in r.tool_calls]})
            rounds += 1
            continue
        try:
            return Answer.from_dict(parse_json(r.text)), usage
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
            if json_retry:
                raise LLMOutputError(r.text) from e
            json_retry = True
            rounds = max(rounds, max_tool_rounds) + 1
            messages.append({"role": "assistant", "content": r.text or "(empty)"})
            _add_user_text(messages, JSON_NUDGE)
