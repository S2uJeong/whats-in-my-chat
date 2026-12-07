import re

from app.agents.verify.checks.base import Issue, VerifyContext, cited_messages


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


class CitationsExist:
    name, kind, stage = "citations_exist", "code", 1
    cases = ["demo_me_place_time"]

    def applies(self, qtype):
        return True

    async def run(self, ctx: VerifyContext) -> list[Issue]:
        present = cited_messages(ctx)
        issues = []
        for i, cl in enumerate(ctx.answer.claims):
            if not cl.citations:
                issues.append(Issue(self.name, i, "근거 인용이 없음"))
            for c in cl.citations:
                if c.seq not in present:
                    issues.append(Issue(self.name, i, f"#{c.seq} 메시지가 대화에 없음"))
        return issues


class QuotesMatch:
    name, kind, stage = "quotes_match", "code", 1
    cases = ["demo_me_place_time"]

    def applies(self, qtype):
        return True

    async def run(self, ctx: VerifyContext) -> list[Issue]:
        present = cited_messages(ctx)
        issues = []
        for i, cl in enumerate(ctx.answer.claims):
            for c in cl.citations:
                m = present.get(c.seq)
                if m is None:
                    continue
                q = _norm(c.quote)
                if not q or q not in _norm(m.content):
                    issues.append(Issue(self.name, i, f"#{c.seq} 인용 문구 '{c.quote}'가 원문과 다름"))
        return issues
