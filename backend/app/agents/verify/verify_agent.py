from __future__ import annotations

from dataclasses import dataclass

from app.agents.verify.checks.base import Check, Issue, VerifyContext
from app.llm.provider import LLMOutputError, Usage

__all__ = ["Verdict", "VerifyContext", "Issue", "verify", "default_checks"]


@dataclass
class Verdict:
    passed: bool
    issues: list[Issue]
    stages_run: list[int]


def default_checks() -> list[Check]:
    from app.agents.verify.checks.citations import CitationsExist, QuotesMatch
    from app.agents.verify.checks.dates import DatesMatchAnnotations
    from app.agents.verify.checks.recency import RecencyCoverage
    from app.agents.verify.checks.support import Support

    return [CitationsExist(), QuotesMatch(), DatesMatchAnnotations(), Support(), RecencyCoverage()]


async def verify(ctx: VerifyContext, checks: list[Check] | None = None) -> tuple[Verdict, Usage]:
    checks = default_checks() if checks is None else checks
    stages = [3] if ctx.answer.not_found else [1, 2, 3]
    run: list[int] = []
    for stage in stages:
        issues: list[Issue] = []
        for c in checks:
            if c.stage == stage and c.applies(ctx.qtype):
                try:
                    issues.extend(await c.run(ctx))
                except LLMOutputError:
                    issues.append(Issue(c.name, None, "검증 모델 출력 오류로 확인하지 못함"))
        run.append(stage)
        if issues:
            return Verdict(False, issues, run), ctx.usage
    return Verdict(True, [], run), ctx.usage
