import json

from app.agents.verify.checks.base import Issue, VerifyContext
from app.domain import QuestionType
from app.llm.provider import LLMOutputError, parse_json
from app.prompting.assemble import build_system

MAX_ROUNDS = 4


class RecencyCoverage:
    name, kind, stage = "recency_coverage", "llm", 3
    cases = ["demo_reversal_29", "demo_each_friend", "demo_book_not_found"]

    def applies(self, qtype):
        return True

    def _prompt(self, ctx: VerifyContext) -> str:
        ans = json.dumps({"answer": ctx.answer.answer, "not_found": ctx.answer.not_found,
                          "claims": [{"text": c.text, "citations": [x.seq for x in c.citations]}
                                     for c in ctx.answer.claims]}, ensure_ascii=False)
        checks = ["인용 메시지 이후에 같은 주제로 내용이 바뀌거나 번복·정정된 것이 있는지 도구로 찾아 확인하라."]
        if ctx.qtype == QuestionType.PER_SPEAKER_STATE:
            checks.append("질문이 여러 사람 각자를 묻는다. list_speakers로 (친구) 화자를 확인하고 빠진 사람이 없는지 보라.")
        if ctx.answer.not_found:
            checks = ["분석가는 대화에서 답을 못 찾았다고 했다. 도구로 다시 찾아 정말 없는지 확인하라."]
        return (f"질문: {ctx.question}\n분석가의 답: {ans}\n\n" + "\n".join(f"- {c}" for c in checks) +
                '\n문제가 없으면 {"ok": true, "issues": []}, 있으면 {"ok": false, "issues": ["구체적 사유와 #번호"]} JSON만 출력.')

    async def run(self, ctx: VerifyContext) -> list[Issue]:
        system = build_system("verify", ctx.qtype, ctx.rules)
        messages = [{"role": "user", "content": self._prompt(ctx)}]
        for rnd in range(MAX_ROUNDS + 2):
            use_tools = rnd < MAX_ROUNDS
            r = await ctx.llm.complete("verify", system, messages, ctx.tools.TOOL_SPECS, 2048,
                                       None if use_tools else {"type": "none"})
            ctx.usage = ctx.usage + r.usage
            if r.tool_calls and use_tools:
                messages.append({"role": "assistant", "content": r.content})
                messages.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": c.id, "content": ctx.tools.call(c.name, c.args)}
                    for c in r.tool_calls]})
                continue
            try:
                data = parse_json(r.text)
                if not isinstance(data, dict):
                    raise ValueError("expected an object")
            except ValueError:
                messages.append({"role": "assistant", "content": r.text or "(empty)"})
                messages.append({"role": "user", "content": "JSON만 다시 출력하세요."})
                continue
            if data.get("ok"):
                return []
            return [Issue(self.name, None, str(s)) for s in data.get("issues") or ["검증 실패"]]
        raise LLMOutputError("recency_coverage: no valid JSON")
