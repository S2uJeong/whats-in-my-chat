from __future__ import annotations

from typing import Protocol

from app.domain import Annotation, Message
from app.store import repo


class Enricher(Protocol):
    name: str
    version: int
    cases: list[str]

    def applies(self, msg: Message) -> bool: ...

    def enrich(self, msg: Message) -> list[Annotation]: ...


def default_enrichers() -> list[Enricher]:
    from app.agents.input.enrichers.relative_date import RelativeDateEnricher

    return [RelativeDateEnricher()]


def run_enrichers(conn, conversation_id: int, enrichers: list[Enricher] | None = None) -> dict[str, int]:
    enrichers = default_enrichers() if enrichers is None else enrichers
    msgs = repo.messages(conn, conversation_id)
    max_seq = msgs[-1].seq if msgs else 0
    result = {}
    for e in enrichers:
        row = conn.execute("select version, last_seq from enricher_runs where conversation_id=? and source=?",
                           (conversation_id, e.name)).fetchone()
        if row is None or row[0] != e.version:
            conn.execute("delete from annotations where source=? and message_id in "
                         "(select id from messages where conversation_id=?)", (e.name, conversation_id))
            start = 0
        else:
            start = row[1]
        anns = []
        for m in msgs:
            if m.seq > start and e.applies(m):
                anns.extend(e.enrich(m))
        repo.add_annotations(conn, anns)
        conn.execute("insert into enricher_runs(user_id, conversation_id, source, version, last_seq) values (?,?,?,?,?) "
                     "on conflict(conversation_id, source) do update set version=excluded.version, last_seq=excluded.last_seq",
                     (repo.USER, conversation_id, e.name, e.version, max_seq))
        conn.commit()
        result[e.name] = len(anns)
    return result
