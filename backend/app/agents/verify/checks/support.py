from app.agents.verify.checks.base import Issue, VerifyContext, cited_messages
from app.llm.provider import complete_json
from app.prompting.assemble import build_system
from app.prompting.format import format_message
from app.store import repo


class Support:
    name, kind, stage = "support", "llm", 2
    cases = ["demo_me_place_time"]

    def applies(self, qtype):
        return True

    async def run(self, ctx: VerifyContext) -> list[Issue]:
        present = cited_messages(ctx)
        anns = repo.annotations_for(ctx.conn, [m.id for m in present.values()])
        parts = []
        for i, cl in enumerate(ctx.answer.claims):
            lines = [format_message(present[c.seq], anns.get(present[c.seq].id, []))
                     for c in cl.citations if c.seq in present]
            parts.append(f"[{i}] 주장: {cl.text}\n근거:\n" + "\n".join(lines))
        prompt = (f"질문: {ctx.question}\n\n" + "\n\n".join(parts) +
                  '\n\n각 주장이 근거 메시지로 실제 뒷받침되는지 판단하라. 제안·추측을 확정처럼 쓰면 뒷받침되지 않음.\n'
                  '출력: [{"index": 0, "supported": true, "reason": "..."}] 형식의 JSON 배열만.')
        data, usage = await complete_json(ctx.llm, "verify", build_system("verify", ctx.qtype, ctx.rules),
                                          [{"role": "user", "content": prompt}], 2048)
        ctx.usage = ctx.usage + usage
        if isinstance(data, dict):  # tolerate {"results": [...]} wrappers
            data = next((v for v in data.values() if isinstance(v, list)), [])
        return [Issue(self.name, int(d["index"]) if str(d.get("index", "")).isdigit() else None,
                      str(d.get("reason", "")))
                for d in data if isinstance(d, dict) and not d.get("supported", False)]
