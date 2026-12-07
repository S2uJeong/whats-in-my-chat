import re
from datetime import date

from app.agents.verify.checks.base import Issue, VerifyContext, cited_messages
from app.store import repo

_ISO = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_MD = re.compile(r"(\d{1,2})월\s*(\d{1,2})일")


class DatesMatchAnnotations:
    name, kind, stage = "dates_match_annotations", "code", 1
    cases = ["demo_relative_saturday"]

    def applies(self, qtype):
        return True

    async def run(self, ctx: VerifyContext) -> list[Issue]:
        present = cited_messages(ctx)
        issues = []
        for i, cl in enumerate(ctx.answer.claims):
            msgs = [present[c.seq] for c in cl.citations if c.seq in present]
            anns = repo.annotations_for(ctx.conn, [m.id for m in msgs])
            ann_dates = {date.fromisoformat(a.value[:10]) for v in anns.values() for a in v if a.kind == "date"}
            if not ann_dates:
                continue
            allowed = ann_dates | {m.sent_at.date() for m in msgs}
            allowed_md = {(d.month, d.day) for d in allowed}
            for y, mo, d in _ISO.findall(cl.text):
                if date(int(y), int(mo), int(d)) not in allowed:
                    issues.append(Issue(self.name, i, f"{y}-{mo}-{d}가 인용 메시지의 날짜 주석과 다름"))
            for mo, d in _MD.findall(_ISO.sub("", cl.text)):
                if (int(mo), int(d)) not in allowed_md:
                    issues.append(Issue(self.name, i, f"{mo}월 {d}일이 인용 메시지의 날짜 주석과 다름"))
        return issues
