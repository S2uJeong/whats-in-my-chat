from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from app.domain import Answer, QuestionType
from app.llm.provider import LLM, Usage
from app.prompting.rules import Rule


@dataclass
class Issue:
    check: str
    claim_index: int | None
    reason: str


@dataclass
class VerifyContext:
    conn: object
    conversation_id: int
    question: str
    qtype: QuestionType
    answer: Answer
    llm: LLM
    tools: object
    rules: list[Rule]
    usage: Usage = field(default_factory=Usage)


class Check(Protocol):
    name: str
    kind: Literal["code", "llm"]
    stage: Literal[1, 2, 3]
    cases: list[str]

    def applies(self, qtype: QuestionType) -> bool: ...

    async def run(self, ctx: VerifyContext) -> list[Issue]: ...


def cited_messages(ctx: VerifyContext):
    from app.store import repo

    seqs = sorted({c.seq for cl in ctx.answer.claims for c in cl.citations})
    if not seqs:
        return {}
    q = ("select seq from messages where conversation_id=? and seq in (" + ",".join("?" * len(seqs)) + ")")
    present = {r[0] for r in ctx.conn.execute(q, (ctx.conversation_id, *seqs))}
    out = {}
    for s in present:
        out[s] = repo.messages(ctx.conn, ctx.conversation_id, s, s)[0]
    return out
