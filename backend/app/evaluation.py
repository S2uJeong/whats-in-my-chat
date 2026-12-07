from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from app.agents.input.enrichers.base import run_enrichers
from app.agents.input.input_agent import process_conversation
from app.domain import Answer, Role
from app.graph import ask
from app.parsers.archive import parse_upload
from app.store import repo
from app.store.db import connect


@dataclass
class Case:
    id: str
    fixture: str
    me: str
    question: str
    expect_contains: list = field(default_factory=list)  # item: str or list[str] (any-of)
    expect_not_contains: list[str] = field(default_factory=list)
    expect_not_found: bool = False


def load_cases(directory: Path) -> list[Case]:
    out = []
    for p in sorted(Path(directory).glob("*.yaml")):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        out.append(Case(d["id"], d["fixture"], d["me"], d["question"], d.get("expect_contains") or [],
                        d.get("expect_not_contains") or [], bool(d.get("expect_not_found", False))))
    return out


def score(case: Case, answer: Answer) -> bool:
    if case.expect_not_found:
        return answer.not_found
    if answer.not_found:
        return False
    text = answer.answer + " " + " ".join(c.text for c in answer.claims)
    for item in case.expect_contains:
        options = item if isinstance(item, list) else [item]
        if not any(o in text for o in options):
            return False
    return not any(n in answer.answer for n in case.expect_not_contains)


def prepare_conversation(conn, fixture_path: Path, me: str) -> int:
    pf = parse_upload(fixture_path.name, fixture_path.read_bytes())
    cid = repo.create_conversation(conn, pf.room_name, pf.source_type)
    names = {m.speaker for m in pf.messages if m.speaker}
    repo.upsert_speakers(conn, cid, {n: (Role.ME if n == me else Role.FRIEND) for n in names})
    up = repo.create_upload(conn, cid, fixture_path.name)
    repo.append_messages(conn, cid, up, pf.messages)
    run_enrichers(conn, cid)
    return cid


async def run_case(case: Case, fixtures_dir: Path, llm, embedder, settings) -> dict:
    conn = connect(":memory:")
    try:
        cid = prepare_conversation(conn, Path(fixtures_dir) / case.fixture, case.me)
        await process_conversation(conn, cid, llm, embedder, settings)
        r = await ask(conn, cid, case.question, llm, embedder, settings)
        return {"id": case.id, "passed": score(case, r.answer), "verified": r.verdict.passed,
                "retries": r.retries, "tokens": r.usage.input_tokens + r.usage.output_tokens,
                "answer": r.answer.answer}
    finally:
        conn.close()
